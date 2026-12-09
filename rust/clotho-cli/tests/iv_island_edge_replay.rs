//! Synthetic, same-input geometry transfer. No instrument or measured device data.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
// One binary-exact current unit in ampere, close to (but not exactly) 1 µA.
const Q: f64 = 1.0 / 1048576.0;
const EDGE: World = World { delta: 0., k: 0.5, b: 1., leak: 0. };
const LITH: World = World { delta: 0.5, k: 0., b: 0., leak: 0. };
const CAL: [[i32; 3]; 5] = [[16,16,1],[16,20,1],[12,16,1],[24,28,2],[24,28,1]];
const HELD: [i32; 3] = [36,42,3]; // three parallel, mutually isolated 3×4 rectangles
const LABELS: [&str; 2] = ["edge", "lith"];

#[derive(Clone, Copy)]
struct World { delta: f64, k: f64, b: f64, leak: f64 }
impl World {
    fn current(self, [a,p,n]:[i32;3])->f64 {
        let (a,p,n)=(f64::from(a), f64::from(p), f64::from(n));
        let d=self.delta;
        a+p*d+4.*n*d*d + self.k*(p+8.*n*d) + self.b + n*self.leak
    }
    fn calibration(self) -> [f64; 5] { CAL.map(|geom| self.current(geom)) }
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("clotho-island-replay-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, args:&[&str])->Output {
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(args).output().unwrap()
    }
    fn put(&self, file:&str, contents:impl AsRef<[u8]>) { fs::write(self.0.join(file),contents).unwrap(); }
    fn audit(&self, packet:&Value)->Value {
        self.put("packet",serde_json::to_vec(packet).unwrap());
        let out=format!("audit-{}.json",NEXT.fetch_add(1,Ordering::Relaxed));
        success(self.run(&["audit-iv-island-edge","--input","packet","--out",&out]));
        serde_json::from_slice(&fs::read(self.0.join(out)).unwrap()).unwrap()
    }
    // Same five features/targets on every call; no query label in the query file.
    fn ridge(&self, raw:[f64;5], features:&str)->f64 {
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let model=format!("m{n}.json"); let output=format!("p{n}.csv");
        let mut data=String::from("area,perimeter,islands,current\n");
        for ([a,p,i],y) in CAL.into_iter().zip(raw) { data.push_str(&format!("{a},{p},{i},{y}\n")); }
        self.put("train.csv",data);
        success(self.run(&["fit","--csv","train.csv","--model","ridge","--alpha","0","--features",features,
            "--target","current","--ridge-inference","true","--out",&model]));
        fs::remove_file(self.0.join("train.csv")).unwrap();
        let [a,p,i]=HELD;
        self.put("query.csv",format!("area,perimeter,islands\n{a},{p},{i}\n"));
        success(self.run(&["predict","--artifact",&model,"--ridge-inference","true","--csv","query.csv","--out",&output]));
        let p=fs::read_to_string(self.0.join(output)).unwrap();
        p.lines().nth(1).unwrap().split(',').nth(1).unwrap().parse().unwrap()
    }
}
impl Drop for Temp { fn drop(&mut self) { let _=fs::remove_dir_all(&self.0); } }
fn success(out:Output) { assert!(out.status.success(),"{}",String::from_utf8_lossy(&out.stderr)); }

fn rect(cx:f64,w:f64,h:f64)->Value { json!({"cx_um":cx,"cy_um":0.,"width_um":w,"height_um":h}) }
fn point(v:f64)->[f64;2] { [v,v] }
fn band(a:f64,b:f64)->[f64;2] { [a.min(b),a.max(b)] }
fn packet(reads:[[f64;2];5],leak:Option<[f64;2]>,candidates:Vec<Value>)->Value {
    json!({"schema":"clotho.iv-island-edge.v1","common_regime":true,"isotropic_miter_model":true,
        "layout":{"delta_um":[0.,0.5],"x":rect(0.,4.,4.),"y":rect(0.,2.,8.),"z":rect(0.,2.,6.),
            "s":rect(0.,2.,12.),"d":[rect(0.,3.,4.),rect(8.,3.,4.)]},
        "readings_a":reads,"per_island_leak_a":leak,"candidate_forecasts":candidates})
}
fn candidate(id:&str,w:World,scale:f64)->Value {
    json!({"id":id,"readings_a":w.calibration().map(|v|point(v*scale)), "held_a":[point(w.current(HELD)*scale)]})
}
fn models(scale:f64)->Vec<Value> { vec![candidate("edge",EDGE,scale),candidate("lith",LITH,scale)] }

#[test]
fn topology_predicts_a_held_triple_but_does_not_beat_the_correct_affine_baseline() {
    let t=Temp::new();
    // Same learned calibration geometry in both arms: all four singles alias.
    let e=EDGE.calibration(); let l=LITH.calibration();
    assert_eq!((e,l),([25.,27.,21.,39.,39.],[25.,27.,21.,40.,39.]));
    assert_eq!((EDGE.current(HELD),LITH.current(HELD)),(58.,60.));
    for scale in [-Q,Q/2.,Q] {
        for (wi,w) in [EDGE,LITH].into_iter().enumerate() {
            let truth=w.current(HELD)*scale;
            let reads=w.calibration().map(|v|v*scale);
            let mut q=packet(reads.map(point),Some([0.,0.]),models(scale));
            let a=t.audit(&q);
            assert_eq!(a["status"],["positive_excludes_zero_edge","zero_compatible"][wi]);
            assert_eq!(a["compatible_candidates"],json!([LABELS[wi]]));
            assert_eq!(a["prior_held_hull_a"],json!([band(58.*scale,60.*scale)]));
            assert_eq!(a["held_hull_a"],json!([point(truth)]));
            let correct=t.ridge(reads,"area,perimeter,islands");
            let blind=t.ridge(reads,"area,perimeter");
            let blind_ref=if wi==0 {58.} else {3191./54.};
            assert!((correct-truth).abs()<scale.abs()*1e-9,"{correct} vs {truth}");
            assert!((blind-blind_ref*scale).abs()<scale.abs()*1e-9,"blind: {blind}");
            // Withhold the one read that distinguishes mechanisms. Never send a held label.
            q["readings_a"][3]=Value::Null;
            let h=t.audit(&q);
            assert_eq!(h["status"],"missing_readings");
            assert_eq!(h["compatible_candidates"],json!(LABELS));
            assert_eq!(h["held_hull_a"],h["prior_held_hull_a"]);
        }
    }
}

#[test]
fn bounded_leak_permits_a_real_edge_and_zero_edge_to_match_every_geometry() {
    let t=Temp::new();
    // Add one measured unit per island to E and reduce its common offset by one.
    let aliased=World { b:0.,leak:1.,..EDGE };
    for a in [1,5,24,36,95] { for p in [4,16,28,42] { for n in [1,2,3,7] {
        assert_eq!(aliased.current([a,p,n]),LITH.current([a,p,n]));
    } } }
    let mut q=packet(LITH.calibration().map(|v|point(v*Q)),Some([0.,Q]),
        vec![candidate("edge+leak",aliased,Q),candidate("lith",LITH,Q)]);
    let a=t.audit(&q);
    assert_eq!(a["status"],"zero_compatible");
    assert_eq!(a["compatible_candidates"],json!(["edge+leak","lith"]));
    assert_eq!(a["held_hull_a"],json!([[60.*Q,60.*Q]]));
    // Independent upper/lower forecasts across the range 0..1 previously allowed for leak.
    // For E let b = 1-leak. Singles stay fixed; the double and triple vary by leak and 2*leak.
    let mut uncertain=candidate("edge+unsure-leak",EDGE,Q);
    uncertain["readings_a"][3]=json!([39.*Q,40.*Q]);
    uncertain["held_a"]=json!([[58.*Q,60.*Q]]);
    q["candidate_forecasts"]=json!([uncertain,candidate("lith",LITH,Q)]);
    let a=t.audit(&q);
    assert_eq!(a["compatible_candidates"],json!(["edge+unsure-leak","lith"]));
    assert_eq!(a["held_hull_a"],json!([[58.*Q,60.*Q]])); // outer hull, not a feasible sharp interval
    q["per_island_leak_a"]=Value::Null;
    let h=t.audit(&q);
    assert_eq!(h["status"],"unbounded_island_leak"); assert_eq!(h["conditioning_status"],"hold_prior");
}

#[test]
fn unknown_centre_plus_error_bound_has_a_different_discrimination_threshold() {
    let t=Temp::new();
    // For nominally centered equal bands, min(16T)/Q² = 4-16e up through e=1/4.
    for e in [0.,1./16.,1./8.,7./32.,1./4.] {
        let b=EDGE.calibration().map(|v|[(v-e)*Q,(v+e)*Q]);
        let a=t.audit(&packet(b,Some([0.,0.]),vec![]));
        assert_eq!(a["invariant_16_a2"][0].as_f64(),Some((4.-16.*e)*Q*Q));
        assert_eq!(a["status"],if e<0.25 {"positive_excludes_zero_edge"} else {"zero_compatible"});
    }
    // The noisy centre is unknown too. Exhaust all 32 signs for five reads at each radius.
    for e in [1./16.,1./8.] {
        let mut positives=0;
        for (wi,w) in [EDGE,LITH].into_iter().enumerate() {
            for mask in 0..32 {
                let v=w.calibration();
                let b=std::array::from_fn(|i|{
                    let center=v[i] + if mask & (1<<i)!=0 {e} else {-e};
                    [(center-e)*Q,(center+e)*Q]
                });
                let a=t.audit(&packet(b,Some([0.,0.]),models(Q)));
                // True currents are in all boxes. No incorrect hard rejection.
                assert_eq!(a["compatible_candidates"],json!([LABELS[wi]]));
                if wi==1 { assert_eq!(a["status"],"zero_compatible"); }
                else if a["status"]=="positive_excludes_zero_edge" { positives+=1; }
                else { assert_eq!(a["status"],"zero_compatible"); }
            }
        }
        // At e=1/8, exactly the worst noisy centre makes the E interval touch zero.
        assert_eq!(positives,if e<0.125 {32} else {31});
    }
}

#[test]
fn sense_regime_layout_and_axis_bias_can_each_block_false_certificates() {
    let t=Temp::new();
    let mut q=packet(EDGE.calibration().map(|v|point(v*Q)),Some([0.,0.]),models(Q));
    q["common_regime"]=json!(false);
    let h=t.audit(&q); assert_eq!(h["status"],"hold_regime"); assert_eq!(h["compatible_candidates"],json!(LABELS));
    q["common_regime"]=json!(true);
    // The two islands only touch at the largest declared delta (.5 µm); additivity is not certified.
    q["layout"]["d"][1]["cx_um"]=json!(4.);
    let h=t.audit(&q); assert_eq!(h["status"],"hold_layout"); assert_eq!(h["held_hull_a"],h["prior_held_hull_a"]);
    q["layout"]["d"][1]["cx_um"]=json!(8.);
    // Pure area with horizontal bias .5 µm, vertical bias 0; the isotropic model does not apply.
    q["readings_a"]=json!([20.,24.,18.,32.,36.].map(|v|point(v*Q)));
    q["isotropic_miter_model"]=json!(false);
    let h=t.audit(&q); assert_eq!(h["status"],"hold_geometry_model"); assert_eq!(h["conditioning_status"],"hold_prior");
    // A separate violated single-rectangle closure blocks an apparent positive invariant.
    q["isotropic_miter_model"]=json!(true);
    q["readings_a"]=json!([25.,27.,21.,39.,40.].map(|v|point(v*Q)));
    let h=t.audit(&q);
    assert_eq!(h["status"],"positive_excludes_zero_edge");
    assert_eq!(h["model_disposition"],"model_rejected_by_single_rectangle_closure");
    assert_eq!(h["single_rectangle_closure"]["residual_a"],json!([Q,Q]));
    assert_eq!(h["held_hull_a"],h["prior_held_hull_a"]);
    // An off-family observation does not justify picking a mechanism or silently narrowing the prior.
    q["isotropic_miter_model"]=json!(true);
    q["readings_a"]=json!([25.,27.,21.,41.,39.].map(|v|point(v*Q)));
    let h=t.audit(&q); assert_eq!(h["status"],"negative_rejects_model"); assert_eq!(h["held_hull_a"],h["prior_held_hull_a"]);
}

#[test]
fn exact_shared_current_improves_on_decoupled_ranges_and_survives_unit_changes() {
    let t=Temp::new();
    // F=(X-22)^2+2 on [21,24], not independent distances using two different X values.
    // The minimum occurs at X=22, not at a vertex; the independent relaxation spans [-9,18].
    let b=[[21.,24.],[20.,20.],[21.5,21.5],[4.,4.],[0.,0.]];
    for (scale,offset) in [(Q,0.),(8.*Q,-128.*Q),(Q/4.,(1u64<<39) as f64*Q)] {
        let r=b.map(|v|v.map(|x|x*scale+offset));
        let a=t.audit(&packet(r,Some([0.,0.]),vec![]));
        assert_eq!(a["status"],"positive_excludes_zero_edge");
        assert_eq!(a["invariant_16_a2"],json!([2.*scale*scale,6.*scale*scale]));
    }
    // Positive exact squares may underflow binary64. Status must not use displayed zero.
    let s=f64::MIN_POSITIVE;
    let a=t.audit(&packet(EDGE.calibration().map(|v|point(v*s)),Some([0.,0.]),vec![]));
    assert_eq!(a["status"],"positive_excludes_zero_edge");
    assert_eq!(a["invariant_16_a2"][0],0.);
}
