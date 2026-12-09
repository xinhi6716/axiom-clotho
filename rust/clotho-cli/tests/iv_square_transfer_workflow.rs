use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};

static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new()->Self{
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-square-transfer-{}-{t}-{n}",std::process::id()));
        fs::create_dir(&p).unwrap();Self(p)
    }
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn run(d:&Path,cmd:&str,args:&[&str])->Output{
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(cmd).args(args).current_dir(d).output().unwrap()
}
fn write(d:&Path,p:&str,v:&Value){fs::write(d.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn read(d:&Path,p:&str)->Value {serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()}
fn sha(d:&Path,p:&str)->String{format!("{:x}",Sha256::digest(fs::read(d.join(p)).unwrap()))}
fn success(r:Output){assert!(r.status.success(),"{:?}",r)}
fn schema(stem:&str,kind:&str)->String{format!("clotho.iv-square-{stem}-{kind}.v1")}
fn issue(d:&Path,stem:&str,c:Value){
    write(d,"query",&json!({"schema":schema(stem,"query"),"case_id":"cal","config":c}));
    success(run(d,&format!("predict-iv-square-{stem}"),&["--input","query","--out","issued"]));
}
fn score(d:&Path,stem:&str,obs:Value,out:&str)->Output{
    write(d,"held",&json!({"schema":schema(stem,"observed"),"case_id":"cal","prediction_sha256":sha(d,"issued"),"qualified":true,"observation":obs}));
    run(d,&format!("score-iv-square-{stem}"),&["--input","held","--prediction","issued","--out",out])
}

#[test]
fn actual_port_current_follows_matched_local_fixture_and_holds_beyond_support(){
    let t=Temp::new();let d=&t.0;let stem="registered-port";
    let sw=|side|json!({"side":side,"current_a":[-2,0,2],"port_v":[-12,0,12],"interpolate":[true,true]});
    issue(d,stem,json!({"held_side":3,"query_port_v":[-3,3,30],
        "sweeps":[sw(1),sw(2),sw(4)],
        "pairs":[{"id":"a","current_a":[0,1],"port_v":[0,2],"independently_matched":true},
          {"id":"b","current_a":[1,2],"port_v":[4,12],"independently_matched":true},
          {"id":"independent","current_a":[0,2],"port_v":[1,11],"independently_matched":true}],
        "qualified_current_a":[-3,3],"common_branch_and_path_qualified":true,"max_bisections":72}));
    let q=read(d,"issued");
    assert_eq!(q["forecast"]["status"],"projected");
    let obs=json!({"held_side":3,"readings":[{"index":0,"port_v":-3,"current_a":[-1,-1]},
        {"index":1,"port_v":3,"current_a":[0.9,1.1]},{"index":2,"port_v":30,"current_a":[1,2]}]});
    success(score(d,stem,obs,"scored"));
    let s=read(d,"scored");
    assert_eq!(s["score"]["readings"][0]["relation"],"intersects_support");
    assert_eq!(s["score"]["readings"][1]["relation"],"intersects_support");
    assert_eq!(s["score"]["readings"][2]["relation"],"hold");
    assert!(!score(d,stem,json!({"held_side":3,"readings":[{"index":0,"port_v":3,"current_a":[1,1]}]}),"substitute").status.success());
}

#[test]
fn fixed_short_joint_spectrum_binds_plane_frequency_case_and_exact_points(){
    let t=Temp::new();let d=&t.0;let stem="short-spectrum";
    let disk=json!({"center":[8,0],"radius":0});
    issue(d,stem,json!({"train_sides":[1,2,4],"held_sides":[3,5],"frequency_hz":1000,
        "short":[10,0],"sources":[disk.clone(),disk.clone(),disk],"qualified":true}));
    let h=|x,f|json!({"frequency_hz":f,"readings":[{"index":0,"held_side":3,"measured":[8,0]},
        {"index":1,"held_side":5,"measured":[x,0]}]});
    success(score(d,stem,h(8,1000),"inside"));
    assert_eq!(read(d,"inside")["score"]["joint_same_source_disk_witness"],true);
    success(score(d,stem,h(0,1000),"outside"));
    assert_eq!(read(d,"outside")["score"]["relation"],"outside_support");
    assert!(!score(d,stem,h(8,1001),"changed_frequency").status.success());
    let mut issued=read(d,"issued");
    issued["forecast"]["status"]=json!("changed");write(d,"issued",&issued);
    assert!(!score(d,stem,h(8,1000),"rehash").status.success());
}

const QFIT:&str="fit-iv-square-quotient";
const QCAL:&str="calibrate-iv-square-quotient";
const QP:&str="predict-iv-square-quotient";
const QS:&str="score-iv-square-quotient";
fn qtruth(p:f64,j:f64)->f64{1.0+p+2.0*j+p*j}
fn grid()->[f64;3]{[-1.,0.,1.]}
fn train_file()->Value{
    let lots=[-1.,0.,1.].into_iter().enumerate().map(|(i,p)|json!({
        "owner_id":format!("fit{i}"),"process":p,"densities":grid(),"matched_density_branch_qualified":true,
        "voltage_v":grid().map(|j|[0.,0.,qtruth(p,j),0.,0.])
    })).collect::<Vec<_>>();
    json!({"schema":"clotho.iv-square-quotient-train.v1","sides":[1,2,3,4,5],"density_grid":grid(),"ridge":0,"lots":lots})
}
fn cal_file(g:usize)->Value{
    let mut ids=Vec::new();let mut lots=Vec::new();
    for i in 0..g {
        let id=format!("cal{i}");ids.push(id.clone());
        lots.push(json!({"owner_id":id,"process":0,"rows":grid().map(|j|
            json!({"density":j,"matched_density_branch_qualified":true,
                "voltage_v":[[0,0],[0,0],[qtruth(0.,j)+1.,qtruth(0.,j)+1.],[0,0],[0,0]]}))}));
    }
    json!({"schema":"clotho.iv-square-quotient-calibrate.v1","hidden":[false,false,true,false,false],
        "scale_v":[6,6,6],"scale_independent_qualified":true,"alpha":[1,10],"calibration_owner_ids":ids,
        "held_owner_ids":["future"],"lots":lots})
}
fn qfile()->Value{
    json!({"schema":"clotho.iv-square-quotient-query.v1","case_id":"signed","owner_id":"future","process":0.5,
        "matched_density_branch_qualified":true,"rows":grid().map(|j|
            json!({"density":j,"source_voltage_v":[[0,0],[0,0],null,[0,0],[0,0]]}))})
}
fn hfile(d:&Path,outside:bool)->Value{
    json!({"schema":"clotho.iv-square-quotient-observed.v1","case_id":"signed","owner_id":"future","qualified":true,
        "prediction_sha256":sha(d,"prediction"),"rows":grid().map(|j|{
            let v=qtruth(0.5,j)+if outside{100.}else{0.};
            json!({"density":j,"held_voltage_v":[null,null,[v,v],null,null]})
        })})
}

#[test]
fn trained_geometry_residual_predicts_without_training_or_calibration_rows_and_seals_role(){
    let t=Temp::new();let d=&t.0;
    write(d,"training",&train_file());
    success(run(d,QFIT,&["--input","training","--out","fit"]));
    let raw=fs::read_to_string(d.join("fit")).unwrap();
    assert!(raw.contains("coefficients")&&!raw.contains("voltage_v")&&!raw.contains("fit0"));
    fs::remove_file(d.join("training")).unwrap();
    write(d,"calibration",&cal_file(9));
    success(run(d,QCAL,&["--model","fit","--input","calibration","--out","band"]));
    let cal=fs::read_to_string(d.join("band")).unwrap();
    assert!(cal.contains("calibration_lot_ids")&&!cal.contains("voltage_v")&&!cal.contains("future"));
    fs::remove_file(d.join("calibration")).unwrap();
    write(d,"query",&qfile());
    success(run(d,QP,&["--model","fit","--calibration","band","--input","query","--out","prediction"]));
    assert_eq!(read(d,"prediction")["forecast"]["status"],"calibrated");
    assert_eq!(read(d,"prediction")["forecast"]["rank"],9);
    write(d,"held",&hfile(d,false));
    success(run(d,QS,&["--model","fit","--calibration","band","--prediction","prediction","--input","held","--out","scored"]));
    assert_eq!(read(d,"scored")["score"]["all_contained"],true);
    write(d,"outside",&hfile(d,true));
    success(run(d,QS,&["--model","fit","--calibration","band","--prediction","prediction","--input","outside","--out","excluded"]));
    assert_eq!(read(d,"excluded")["score"]["all_intersect"],false);
    let mut bad=qfile();bad["owner_id"]=json!("fit0");write(d,"leak",&bad);
    assert!(!run(d,QP,&["--model","fit","--input","leak","--out","illegal"]).status.success());
    let bad=run(d,QS,&["--model","fit","--prediction","prediction","--input","held","--out","calibration_removed"]);
    assert!(!bad.status.success()&&!d.join("calibration_removed").exists());
}
#[test]
fn eight_reference_lots_cannot_supply_finite_ninety_percent_calibration(){
    let t=Temp::new();let d=&t.0;
    write(d,"training",&train_file());
    success(run(d,QFIT,&["--input","training","--out","fit"]));
    write(d,"calibration",&cal_file(8));
    success(run(d,QCAL,&["--model","fit","--input","calibration","--out","band"]));
    write(d,"query",&qfile());
    success(run(d,QP,&["--model","fit","--calibration","band","--input","query","--out","prediction"]));
    assert_eq!(read(d,"prediction")["forecast"]["status"],"hold_calibrated_band");
    assert_eq!(read(d,"prediction")["forecast"]["rank"],9);
    assert!(read(d,"prediction")["forecast"]["normalized_radius"].is_null());
}
