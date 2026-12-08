use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::{Command, Output}, sync::atomic::{AtomicUsize, Ordering}};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!("clotho-coupon-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn put(&self, n: &str, v: &Value) { fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap(); }
    fn get(&self, n: &str) -> Value { serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap() }
    fn sha(&self) -> String { format!("{:x}", Sha256::digest(fs::read(self.0.join("issued")).unwrap())) }
    fn call(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(args).output().unwrap()
    }
    fn plan(&self) -> Output {
        self.call(&["plan-iv-offset-coupon","--input","plan","--out","issued"])
    }
    fn condition(&self,n:&str) -> Output {
        self.call(&["condition-iv-offset-coupon","--prediction","issued","--input","observation","--out",n])
    }
}
impl Drop for Temp {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}
fn yes(r: Output) { assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr)); }

fn traces(r: f64, intrinsic: f64) -> Vec<Value> {
    [1., 2.].into_iter().enumerate().map(|(k, w)| {
        let a = w*w;
        let p = 4.*w;
        let samples: Vec<_> = (-48..=48).map(|j| {
            let d = f64::from(j)/32.;
            let v = (intrinsic + r*a)*d;
            let y = a*d;
            json!({"voltage_v":[v,v],"current_a":[y,y]})
        }).collect();
        json!({"id":format!("source{k}"),"area_um2":[a,a],"perimeter_um":[p,p],"samples":samples})
    }).collect()
}

fn request() -> Value {
    json!({
        "schema":"clotho.iv-offset-coupon-plan.v1","delta_um":[0.,0.],"rs_ohm":[1.,1.],
        "max_depth":2,"max_leaves":4,"density_scope":"REMOVE",
        "densities_a_per_um2":[-1.,-0.5,0.5,1.],"traces":traces(1.,1.),
        "error_a":0.125,"criterion_target_ordinal":0,
        "target":{"id":"target","area_um2":[16.,16.],"perimeter_um":[16.,16.],"query_voltage_v":[[0.,0.],[1.,1.]]},
        "coupons":[{"id":"b","area_um2":[4.,4.],"perimeter_um":[8.,8.],"query_voltage_v":[[0.,0.]]},
                   {"id":"a","area_um2":[9.,9.],"perimeter_um":[12.,12.],"query_voltage_v":[[0.,0.]]}]
    })
}

#[test]
fn frozen_coupon_tie_is_lexical_and_acquisition_uses_only_selected_coupon() {
    let t = Temp::new();
    let mut q = request();
    q.as_object_mut().unwrap().remove("density_scope");
    t.put("plan",&q);
    yes(t.plan());
    let issued = t.get("issued");
    assert_eq!(issued["selection_mode"],"finite_minimax");
    assert_eq!(issued["best_ids"],json!(["a","b"]));
    assert_eq!(issued["selected_coupon"]["id"],"a");
    let digest = t.sha();
    let mut f = json!({"schema":"clotho.iv-offset-coupon-observation.v1","prediction_sha256":digest,"coupon_id":"a","observed_a":[null]});
    t.put("observation",&f);
    yes(t.condition("unobserved"));
    let missing = t.get("unobserved");
    assert_eq!(missing["status"],"unobserved");
    assert_eq!(missing["prior_target"],missing["conditioned_target"]);
    f["observed_a"] = json!([[0.,0.]]);
    t.put("observation",&f);
    yes(t.condition("accepted"));
    assert_eq!(t.get("accepted")["surviving_cells"],json!([0]));
    let old = fs::read(t.0.join("accepted")).unwrap();
    assert!(!t.condition("accepted").status.success());
    assert_eq!(fs::read(t.0.join("accepted")).unwrap(),old);
    f["observed_a"] = json!([[1e6,1e6]]);
    t.put("observation",&f);
    yes(t.condition("falsified"));
    assert_eq!(t.get("falsified")["status"],"all_contradicted");
    assert_eq!(t.get("falsified")["conditioned_target"][0]["current_union_a"],json!([]));
    f["coupon_id"] = json!("b");
    t.put("observation",&f);
    assert!(!t.condition("other").status.success());
    assert!(!t.0.join("other").exists());
    assert_eq!(t.sha(),digest);
}

#[test]
fn plan_rejects_unknown_and_leaking_fields_role_collision_and_shape_errors() {
    let t = Temp::new();
    let base=request();
    t.put("plan",&base);
    assert!(!t.plan().status.success());
    let mut q=base;
    q.as_object_mut().unwrap().remove("density_scope");
    for variant in 0..5 {
        let mut bad=q.clone();
        match variant {
            0=>bad["target"]["current_a"]=json!([0.,0.]),
            1=>bad["target"]["id"]=json!("source0"),
            2=>bad["coupons"][0]["id"]=json!("target"),
            3=>bad["registered_coupon"]=json!("not registered"),
            _=>bad["coupons"][0]["query_voltage_v"]=json!([[0.,0.],[1.,1.]]),
        }
        t.put("plan",&bad);
        assert!(!t.plan().status.success(),"{variant}");
        assert!(!t.0.join("issued").exists());
    }
}

#[test]
fn separately_supported_signed_branches_can_exclude_one_shared_resistance() {
    let t=Temp::new();
    let mut q=json!({
        "schema":"clotho.iv-offset-common-resistance-request.v1",
        "delta_um":[0.,0.],"rs_ohm":[0.,3.],
        "branches":[{"id":"positive","densities_a_per_um2":[1.],"traces":traces(1.,10.)},
                    {"id":"negative","densities_a_per_um2":[-1.],"traces":traces(2.,10.)}]
    });
    let run=|t:&Temp,q:&Value,name:&str| {
        t.put("audit",q);
        t.call(&["audit-iv-offset-common-resistance","--input","audit","--out",name])
    };
    yes(run(&t,&q,"gap"));
    let r=t.get("gap");
    assert_eq!(r["branches"][0]["status"],"outer");
    assert_eq!(r["branches"][1]["status"],"outer");
    assert_eq!(r["common"]["status"],"excluded_across_branches");
    assert_eq!(r["common"]["lower_branch"],"negative");
    assert_eq!(r["common"]["upper_branch"],"positive");
    q["branches"][1]["traces"]=json!(traces(1.,10.));
    yes(run(&t,&q,"overlap"));
    assert_eq!(t.get("overlap")["common"]["status"],"outer");
}
