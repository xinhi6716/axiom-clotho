//! Held-geometry transfer under a declared affine response. The fixtures are
//! synthetic current readings, not a measurement or an independently held lot.
use serde_json::{json, Value};
use std::{
    cmp::Ordering,
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering as AtomicOrder},
};

const Q: f64 = 1.0 / 1_048_576.0; // one exact current unit, in amperes
const TICKS: i64 = 256;
const CAL: [[i32; 3]; 5] = [[16,16,1],[16,20,1],[12,16,1],[24,28,2],[24,28,1]];
const HELD: [i32; 3] = [36,42,3];
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Runner(PathBuf);
impl Runner {
    fn new() -> Self {
        let n = NEXT.fetch_add(1, AtomicOrder::Relaxed);
        let p = std::env::temp_dir().join(format!("clotho-triple-replay-{}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_clotho")).args(args).current_dir(&self.0).output().unwrap()
    }
    fn json(&self, cmd: &str, input: &Value) -> Value {
        let n = NEXT.fetch_add(1, AtomicOrder::Relaxed);
        let out = format!("out-{n}");
        fs::write(self.0.join("packet"), serde_json::to_vec(input).unwrap()).unwrap();
        success(self.invoke(&[cmd, "--input", "packet", "--out", &out]));
        serde_json::from_slice(&fs::read(self.0.join(out)).unwrap()).unwrap()
    }
    // Match the five observations and the inputs A,P,N. Remove original
    // targets before loading the fitted row-free Ridge inference artifact.
    fn ridge(&self, readings: [f64; 5]) -> f64 {
        let n = NEXT.fetch_add(1, AtomicOrder::Relaxed);
        let model = format!("model-{n}.json");
        let output = format!("held-{n}.csv");
        let mut csv = String::from("area,perimeter,islands,current\n");
        for ([a,p,i], y) in CAL.into_iter().zip(readings) {
            csv.push_str(&format!("{a},{p},{i},{y}\n"));
        }
        fs::write(self.0.join("train.csv"), csv).unwrap();
        success(self.invoke(&["fit","--csv","train.csv","--target","current","--model","ridge",
            "--alpha","0","--features","area,perimeter,islands","--ridge-inference","true","--out",&model]));
        fs::remove_file(self.0.join("train.csv")).unwrap();
        let [a,p,i] = HELD;
        fs::write(self.0.join("query.csv"), format!("area,perimeter,islands\n{a},{p},{i}\n")).unwrap();
        success(self.invoke(&["predict","--artifact",&model,"--ridge-inference","true","--csv","query.csv","--out",&output]));
        let raw = fs::read_to_string(self.0.join(output)).unwrap();
        raw.lines().nth(1).unwrap().split(',').nth(1).unwrap().parse().unwrap()
    }
}
impl Drop for Runner { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }
fn success(out: Output) {
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}
fn signal(delta: f64, [a,p,n]: [i32;3], gamma: f64) -> f64 {
    let (a,p,n) = (a as f64, p as f64, n as f64);
    let k = 0.5 - delta;
    let b = 1. - 4.*delta*delta - 8.*k*delta;
    a + p*delta + 4.*n*delta*delta + k*(p+8.*n*delta) + b + gamma*(n-1.)*(n-2.)
}
fn rect(cx: f64, w: f64, h: f64) -> Value {
    json!({"cx_um":cx,"cy_um":0.,"width_um":w,"height_um":h})
}
fn layout() -> Value {
    json!({"delta_um":[0.,0.5],"x":rect(0.,4.,4.),"y":rect(0.,2.,8.),"z":rect(0.,2.,6.),
        "d":[rect(0.,3.,4.),rect(8.,3.,4.)],"s":rect(0.,2.,12.)})
}
fn point(x: f64) -> [f64; 2] { [x,x] }
fn old_bank(run: &Runner, reads: [f64;5], scale: f64) -> Value {
    let bank: Vec<_> = [("edge",0.),("bias",0.5)].into_iter().map(|(id,d)| {
        json!({"id":id,"readings_a":CAL.map(|g|point(scale*signal(d,g,0.))),
               "held_a":[point(scale*signal(d,HELD,0.))]})
    }).collect();
    run.json("audit-iv-island-edge", &json!({"schema":"clotho.iv-island-edge.v1",
        "common_regime":true,"isotropic_miter_model":true,"layout":layout(),
        "readings_a":reads.map(point),"per_island_leak_a":[0.,0.],"candidate_forecasts":bank}))
}
// Independent primal oracle: clip the Y,Z rectangle by Slo <= 3Y-2Z <= Shi.
// In integer input ticks, vertices times six and the forecast times twelve
// are integral, even at intersections whose coordinates have denominator 3.
fn polygon_twelfths(b: [[i64;2];5]) -> Option<[i64;2]> {
    let [x,y,z,d,s]=b;
    let mut minmax: Option<[i64;2]> = None;
    let mut visit = |v:i64,w:i64| {
        let g=3*v-2*w;
        if 6*y[0]<=v && v<=6*y[1] && 6*z[0]<=w && w<=6*z[1] && 6*s[0]<=g && g<=6*s[1] {
            let lo=24*d[0]-6*x[1]+v-2*w;
            let hi=24*d[1]-6*x[0]+v-2*w;
            minmax=Some(minmax.map_or([lo,hi],|[l,h]| [l.min(lo),h.max(hi)]));
        }
    };
    for yv in y { for zv in z { visit(6*yv,6*zv); } }
    for sv in s {
        for yv in y { visit(6*yv,(18*yv-6*sv)/2); }
        for zv in z { visit((6*sv+12*zv)/3,6*zv); }
    }
    minmax
}
// Compare a positive binary64 ampere to n exact twelfths of a tick.
fn compare_amp(x: f64,n: i64) -> Ordering {
    assert!(x>0. && x.is_finite());
    let bits=(x*TICKS as f64/Q).to_bits();
    let e=((bits>>52)&2047) as i32-1023-52;
    assert!(e<0 && e> -70);
    let m=((bits&((1u64<<52)-1))|(1u64<<52)) as i128;
    (12*m).cmp(&((n as i128)<<(-e as u32)))
}
fn tight_enclosure(b: &Value, [l,h]: [i64;2]) {
    let a=b[0].as_f64().unwrap();
    let z=b[1].as_f64().unwrap();
    assert_ne!(compare_amp(a,l), Ordering::Greater);
    assert_eq!(compare_amp(f64::from_bits(a.to_bits()+1),l), Ordering::Greater);
    assert_ne!(compare_amp(z,h), Ordering::Less);
    assert_eq!(compare_amp(f64::from_bits(z.to_bits()-1),h), Ordering::Less);
}
fn knot(branch: &str, voltage: f64, reads: [Option<[f64;2]>;5], discrepancy: Option<[f64;2]>) -> Value {
    json!({"branch":branch,"voltage_v":voltage,"readings_a":reads,
           "target_discrepancy_a":discrepancy,"single_u_a":null})
}
fn packet(knots: Vec<Value>) -> Value {
    json!({"schema":"clotho.iv-island-triple-query.v1","layout":layout(),
        "held":[rect(0.,3.,4.),rect(8.,3.,4.),rect(16.,3.,4.)],
        "common_affine_regime":true,"single_u":null,"knots":knots})
}
fn forecast(run: &Runner, k: Value) -> Value {
    let result=run.json("predict-iv-island-triple",&packet(vec![k]));
    result["knots"][0].clone()
}

#[test]
fn continuum_covers_five_planted_worlds_including_unlisted_signed_regimes() {
    let run=Runner::new();
    let held=[58.,58.875,59.5,59.875,60.];
    let mut old_bank_empty=0;
    for (i,&d) in [0.,0.125,0.25,0.375,0.5].iter().enumerate() {
        let raw=CAL.map(|g|signal(d,g,0.));
        assert_eq!([raw[0],raw[1],raw[2],raw[4]],[25.,27.,21.,39.]);
        assert_eq!(signal(d,HELD,0.),held[i]);
        for scale in [Q,-Q] {
            let obs=raw.map(|v|v*scale);
            let h=held[i]*scale;
            let a=forecast(&run,knot("static",scale.signum()/8.,obs.map(|v|Some(point(v))),Some([0.,0.])));
            assert_eq!(a["status"],"bounded_discrepancy");
            assert_eq!(a["target_a"],json!(point(h)));
            assert_eq!(a["affine_a"],json!(point(h)));
            // The same A,P,N affine point baseline also predicts the held triple;
            // this is not an accuracy win over a correctly specified Ridge model.
            assert!((run.ridge(obs)-h).abs()<scale.abs()*1e-9);
            let finite=old_bank(&run,obs,scale);
            let labels=finite["compatible_candidates"].as_array().unwrap();
            if i==0 || i==4 {
                assert_eq!(labels.len(),1);
                assert_eq!(finite["held_hull_a"],json!([point(h)]));
            } else {
                assert!(labels.is_empty());
                assert_eq!(finite["conditioning_status"],"all_candidates_contradicted");
                old_bank_empty+=1;
            }
        }
    }
    assert_eq!(old_bank_empty,6); // three intermediate worlds × two signs
}

#[test]
fn independently_enumerated_read_error_corners_have_sharp_three_island_predictions() {
    let run=Runner::new();
    let mut positive_improvements=0;
    let mut count=0;
    for d in [0.,0.125,0.25,0.375,0.5] {
        let centres=CAL.map(|g|(signal(d,g,0.)*TICKS as f64) as i64);
        let held=(signal(d,HELD,0.)*TICKS as f64) as i64;
        for e in [3,8,24] {
            for mask in 0..32 {
                let b=std::array::from_fn(|i|{
                    let observed=centres[i]+if mask & (1<<i)==0 {-e} else {e};
                    [observed-e,observed+e]
                });
                let oracle=polygon_twelfths(b).expect("true signed currents lie in the boxes");
                assert!(oracle[0]<=12*held && 12*held<=oracle[1]);
                let reads=b.map(|bounds|Some(bounds.map(|v|v as f64*Q/TICKS as f64)));
                let f=forecast(&run,knot("positive",0.125,reads,Some([0.,0.])));
                assert_eq!(f["status"],"bounded_discrepancy");
                assert_eq!(f["used_single_closure"],true);
                tight_enclosure(&f["affine_a"],oracle);
                let ub=&f["unconditioned_affine_a"];
                let wider=(ub[1].as_f64().unwrap()-ub[0].as_f64().unwrap()) >
                    (f["affine_a"][1].as_f64().unwrap()-f["affine_a"][0].as_f64().unwrap());
                if wider { positive_improvements+=1; }
                count+=1;
            }
        }
    }
    assert_eq!(count,480);
    assert!(positive_improvements>0);
}

#[test]
fn one_closed_boundary_or_unconstrained_nonlinearity_changes_the_claim() {
    let run=Runner::new();
    let d=0.25;
    let y=CAL.map(|g|signal(d,g,0.)*Q);
    let h=signal(d,HELD,0.)*Q;
    // For centered equal halfwidth e, exact restricted radius is (10/3)e.
    // Pick e=3Q/32 so both exact and unconstrained endpoints are binary64.
    let e=3.*Q/32.;
    let mut r=y.map(|v|Some([v-e,v+e]));
    let k=forecast(&run,knot("p",0.125,r,None));
    assert_eq!(k["status"],"conditional_affine");
    assert!(k["target_a"].is_null());
    assert_eq!(k["affine_a"],json!([h-5.*Q/16.,h+5.*Q/16.]));
    assert_eq!(k["unconditioned_affine_a"],json!([h-4.*e,h+4.*e]));
    // Removing only S returns the wider, still valid, four-input forecast.
    r[4]=None;
    let k=forecast(&run,knot("p",0.125,r,None));
    assert_eq!(k["used_single_closure"],false);
    assert_eq!(k["affine_a"],json!([h-4.*e,h+4.*e]));
    r[3]=None;
    assert_eq!(forecast(&run,knot("p",0.125,r,None))["status"],"missing_required_readings");

    // Closure touches exactly one Y boundary; one additional representable ampere step contradicts it.
    let mut r=y.map(|v|Some(point(v)));
    r[1]=Some([y[1],y[1]+Q/8.]);
    let boundary=y[4]+3.*Q/8.;
    r[4]=Some(point(boundary));
    let yes=forecast(&run,knot("p",0.125,r,Some([0.,0.])));
    assert_eq!(yes["target_a"],json!(point(h+Q/16.)));
    r[4]=Some(point(f64::from_bits(boundary.to_bits()+1)));
    let no=forecast(&run,knot("p",0.125,r,Some([0.,0.])));
    assert_eq!(no["status"],"infeasible_closure");
    assert!(no["affine_a"].is_null() && no["target_a"].is_null());

    // All N=1,2 data remain byte-identical with or without gamma. Under this
    // observationally invisible interaction, a triple shifts by 2*gamma.
    let gamma=1.25;
    let raw=CAL.map(|g|signal(d,g,gamma)*Q);
    assert_eq!(raw,y);
    let actual=signal(d,HELD,gamma)*Q;
    let nonlinear=forecast(&run,knot("p",0.125,raw.map(|v|Some(point(v))),None));
    assert_eq!(actual,h+2.*gamma*Q);
    assert!(nonlinear["target_a"].is_null());
    assert_ne!(nonlinear["affine_a"],json!(point(actual)));
    let bounded=forecast(&run,knot("p",0.125,raw.map(|v|Some(point(v))),Some([-2.*gamma*Q,2.*gamma*Q])));
    assert_eq!(bounded["affine_a"],json!(point(h)));
    assert_eq!(bounded["target_a"],json!([h-2.*gamma*Q,actual]));
}

#[test]
fn separate_held_scoring_binds_branch_order_and_forecast_bytes() {
    use sha2::{Digest,Sha256};
    let run=Runner::new();
    let d=0.25;
    let raw=CAL.map(|g|signal(d,g,0.)*Q);
    let h=signal(d,HELD,0.)*Q;
    let reads=raw.map(|v|Some(point(v)));
    let negative=raw.map(|v|Some(point(-v)));
    let p=packet(vec![
        knot("positive",0.125,reads,Some([0.,0.])),
        knot("negative",-0.125,negative,None),
        knot("return",0.125,reads,Some([-Q,Q])),
    ]);
    fs::write(run.0.join("frozen-query"),serde_json::to_vec(&p).unwrap()).unwrap();
    success(run.invoke(&["predict-iv-island-triple","--input","frozen-query","--out","issued"]));
    let bytes=fs::read(run.0.join("issued")).unwrap();
    let digest=format!("{:x}",Sha256::digest(&bytes));
    fs::remove_file(run.0.join("frozen-query")).unwrap();
    let mut obs=json!({"schema":"clotho.iv-island-triple-observed.v1","prediction_sha256":digest,
        "registered_knots":[{"branch":"positive","voltage_v":0.125},{"branch":"negative","voltage_v":-0.125},
                             {"branch":"return","voltage_v":0.125}],
        "observed_a":[point(h),point(-h-Q),[h+0.5*Q,h+1.5*Q]]});
    fs::write(run.0.join("obs"),serde_json::to_vec(&obs).unwrap()).unwrap();
    success(run.invoke(&["score-iv-island-triple","--prediction","issued","--input","obs","--out","score"]));
    let v: Value=serde_json::from_slice(&fs::read(run.0.join("score")).unwrap()).unwrap();
    let rows=v["knots"].as_array().unwrap();
    assert_eq!((rows[0]["affine_relation"].as_str(),rows[0]["target_relation"].as_str()),(Some("contains"),Some("contains")));
    assert_eq!((rows[1]["affine_relation"].as_str(),rows[1]["target_relation"].as_str()),(Some("disjoint"),Some("no_band")));
    assert_eq!((rows[2]["affine_relation"].as_str(),rows[2]["target_relation"].as_str()),(Some("disjoint"),Some("overlap")));
    // Both positive and return have +0.125 V. Voltage-only joins are ambiguous.
    obs["registered_knots"][0]["branch"]=json!("return");
    fs::write(run.0.join("obs"),serde_json::to_vec(&obs).unwrap()).unwrap();
    let bad=run.invoke(&["score-iv-island-triple","--prediction","issued","--input","obs","--out","bad"]);
    assert!(!bad.status.success() && !run.0.join("bad").exists());
    obs["registered_knots"][0]["branch"]=json!("positive");
    obs["prediction_sha256"]=json!("0".repeat(64));
    fs::write(run.0.join("obs"),serde_json::to_vec(&obs).unwrap()).unwrap();
    let bad=run.invoke(&["score-iv-island-triple","--prediction","issued","--input","obs","--out","bad"]);
    assert!(!bad.status.success() && !run.0.join("bad").exists());
}
