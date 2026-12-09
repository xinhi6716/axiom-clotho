//! Black-box synthetic replays, all at fixed state and one signed terminal bias.
//! Only single-mask/one registered pair conductances enter a star fit. Independent
//! pairs are tested later against its frozen bytes. Triple truth never enters either file.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command, sync::atomic::{AtomicUsize, Ordering}};

type Band = [f64; 2];
const IDS: [&str;3] = ["left","middle","right"];
const PAIRS: [[usize;2];3] = [[0,1],[0,2],[1,2]];
const PREDICT: &str = "predict-iv-shared-lead";
const COUNT: &str = "predict-iv-shared-lead-count";
const VALIDATE: &str = "validate-iv-shared-lead";
static SERIAL: AtomicUsize=AtomicUsize::new(0);

struct Runner(PathBuf);
struct Issue { file:String, digest:String, value:Value }
impl Runner {
    fn new() -> Self {
        let p=std::env::temp_dir().join(format!("clotho-shared-lead-replay-{}-{}",
            std::process::id(), SERIAL.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn wire(&self,cmd:&str,query:&Value,issued:Option<&Issue>) -> (String,Vec<u8>) {
        let n=SERIAL.fetch_add(1,Ordering::Relaxed);
        let input=format!("in-{n}.json");
        let output=format!("out-{n}.json");
        fs::write(self.0.join(&input),serde_json::to_vec(query).unwrap()).unwrap();
        let mut command=Command::new(env!("CARGO_BIN_EXE_clotho"));
        command.current_dir(&self.0).args([cmd,"--input",&input,"--out",&output]);
        if let Some(i)=issued { command.args(["--prediction",&i.file]); }
        let result=command.output().unwrap();
        assert!(result.status.success(),"{cmd}: {}\n{query}",
            String::from_utf8_lossy(&result.stderr));
        let bytes=fs::read(self.0.join(&output)).unwrap();
        (output,bytes)
    }
    fn predict(&self,query:&Value)->Issue {
        let (file,bytes)=self.wire(PREDICT,query,None);
        Issue {file,digest:format!("{:x}",Sha256::digest(&bytes)),
            value:serde_json::from_slice(&bytes).unwrap()}
    }
    fn compare(&self,i:&Issue,idx:[usize;2],obs:Option<Band>,qualified:bool)->Value {
        let q=json!({"schema":"clotho.iv-shared-lead-observed.v1",
            "prediction_sha256":i.digest,"branch_ids":IDS,"voltage_v":i.value["voltage_v"],
            "pair_indices":idx,"observed_s":obs,"common_qualified_path":qualified});
        let (_,bytes)=self.wire(VALIDATE,&q,Some(i));
        // Scoring a held pair must not rewrite the issue, even after contradiction.
        assert_eq!(format!("{:x}",Sha256::digest(fs::read(self.0.join(&i.file)).unwrap())),i.digest);
        let score:Value=serde_json::from_slice(&bytes).unwrap();
        assert_eq!(score["prediction_sha256"],i.digest);
        score
    }
    fn count(&self,s:Band,d:Band,b:Option<Band>)->Value {
        let q=json!({"schema":"clotho.iv-shared-lead-count.v1","single_a":s,"double_a":d,
            "background_a":b,"qualified_identical_branches":true});
        let (_,bytes)=self.wire(COUNT,&q,None);
        serde_json::from_slice(&bytes).unwrap()
    }
}
impl Drop for Runner { fn drop(&mut self){let _=fs::remove_dir_all(&self.0);} }

fn point(x:f64)->Band {[x,x]}
fn radius(x:f64,e:f64)->Band {[x-e,x+e]}
fn query(s:[Band;3], idx:[usize;2], pair:Band, v:f64)->Value {
    json!({"schema":"clotho.iv-shared-lead-query.v1","branch_ids":IDS,"voltage_v":v,
        "common_qualified_path":true,"singles_s":s,"calibration_pair":idx,"pair_s":pair})
}
fn band(v:&Value)->Band {
    [v[0].as_f64().unwrap_or_else(||panic!("expected finite lower endpoint in {v}")),
     v[1].as_f64().unwrap_or_else(||panic!("expected finite upper endpoint in {v}"))]
}
fn covers(v:&Value,x:f64) {
    let [l,h]=band(v);
    assert!(l<=x && x<=h,"{x:e} outside [{l:e},{h:e}]");
}
fn close(x:f64,y:f64,eps:f64) {
    assert!((x-y).abs()<=eps,"{x:e} != {y:e} within {eps:e}");
}
fn lead(g:f64,r:f64)->f64 {g/(1.+r*g)}
fn from_intrinsic(g:[f64;3],r:f64,idx:[usize;2],v:f64)->Value {
    // Each independently rounded terminal reading receives a tiny *declared*
    // absolute box. This does not pretend rounded decimal data are exact reals.
    let s=g.map(|x|lead(x,r));
    let p=lead(g[idx[0]]+g[idx[1]],r);
    query(s.map(|x|radius(x,2e-12*x)),idx,radius(p,2e-12*p),v)
}

#[test]
fn heterogeneous_known_leads_recover_unseen_triples_and_beat_zero_lead_on_the_same_roster() {
    let run=Runner::new();
    let mut n=0;
    for g_ms in [[2.,3.,5.],[0.6,1.1,4.2],[7.5,3.75,0.9],[1.,1.,8.],[4.,4.,4.]] {
        for r in [12.5,64.,100.,275.] {
            let g=g_ms.map(|x|x*1e-3);
            let truth=lead(g.iter().sum::<f64>(),r);
            let additive=g.iter().map(|x|lead(*x,r)).sum::<f64>();
            for idx in PAIRS {
                for v in [-0.125,0.125] {
                    let q=from_intrinsic(g,r,idx,v);
                    let f=run.predict(&q);
                    assert_eq!(f.value["status"],"projected");
                    covers(&f.value["resistance_ohm"],r);
                    covers(&f.value["triple_s"],truth);
                    covers(&f.value["additive_s"],additive);
                    let t=band(&f.value["triple_s"]);
                    assert!(t[1]-t[0]<1e-8*truth);
                    // Both no-lead comparators use only issued-packet data.
                    // The first sums three singles. The second keeps the actual
                    // measured calibration pair intact and adds the third single.
                    let rem=3-idx[0]-idx[1];
                    let pair_plus_single=lead(g[idx[0]]+g[idx[1]],r)+lead(g[rem],r);
                    assert!(truth<pair_plus_single && pair_plus_single<additive);
                    n+=1;
                }
            }
        }
    }
    assert_eq!(n,120);
    let g=[0.002,0.003,0.005];
    let canonical=run.predict(&from_intrinsic(g,100.,PAIRS[0],0.125));
    covers(&canonical.value["triple_s"],0.005);
    covers(&canonical.value["additive_s"],95./13.*1e-3);
    close(((95./13.)/5.-1.)*100.,46.15384615384615,1e-12);
}

// Distinct numerical path from the production root formula. Given the terminal
// singles, de-embed them at trial r and combine their intrinsic branches. For
// a qualified positive pair this predicted terminal pair decreases with r.
// This bisection is an independent floating point oracle for well-conditioned
// noisy examples; it is NOT an exact proof or the feasibility test at a pole.
fn inverse_by_bisection(a:f64,b:f64,p:f64)->f64 {
    let (mut l,mut h)=(0.,1./a.max(b));
    for _ in 0..100 {
        let r=(l+h)/2.;
        let ga=a/(1.-r*a);
        let gb=b/(1.-r*b);
        if lead(ga+gb,r)>p {l=r;} else {h=r;}
    }
    (l+h)/2.
}
fn oracle16(s:[Band;3],p:Band)->(Band,Band) {
    let mut r_ext=[f64::INFINITY,f64::NEG_INFINITY];
    let mut t_ext=r_ext;
    for mask in 0..16 {
        let a=s[0][mask&1]; let b=s[1][(mask>>1)&1]; let c=s[2][(mask>>2)&1];
        let r=inverse_by_bisection(a,b,p[(mask>>3)&1]);
        let total=[a,b,c].into_iter().map(|v|v/(1.-r*v)).sum::<f64>();
        let t=lead(total,r);
        r_ext[0]=r_ext[0].min(r); r_ext[1]=r_ext[1].max(r);
        t_ext[0]=t_ext[0].min(t); t_ext[1]=t_ext[1].max(t);
    }
    (r_ext,t_ext)
}
#[test]
fn asymmetric_hard_boxes_agree_with_independent_sixteen_corner_inverse() {
    let run=Runner::new();
    let g=[0.002,0.003,0.005]; let r=100.;
    let centres=g.map(|x|lead(x,r)); let p=lead(g[0]+g[1],r);
    for h in [2.5e-6,1e-5,2.5e-5] {
        for mode in 0..3 {
            let widths=match mode {0=>[1.,1.,1.,1.],1=>[0.5,1.,0.25,0.75],_=>[1.5,0.5,1.,0.5]};
            let s=std::array::from_fn(|j|radius(centres[j],h*widths[j]));
            let pbox=radius(p,h*widths[3]);
            let f=run.predict(&query(s,PAIRS[0],pbox,-0.25));
            assert_eq!(f.value["status"],"projected");
            let (rb,tb)=oracle16(s,pbox);
            for j in 0..2 {
                close(band(&f.value["resistance_ohm"])[j],rb[j],1e-8);
                close(band(&f.value["triple_s"])[j],tb[j],3e-14);
            }
            covers(&f.value["triple_s"],0.005);
            if h==1e-5 && mode==0 {
                close(rb[0],95.50973133,5e-7); close(rb[1],104.47661450,5e-7);
                close(tb[0]*1e3,4.9336507522,5e-9); close(tb[1]*1e3,5.0682641553,5e-9);
            }
        }
    }
}

#[test]
fn closed_zero_lead_poles_and_rounded_additive_boundaries_do_not_swap_sides() {
    let run=Runner::new();
    let s=[0.125,0.25,0.5].map(point);
    let exact=run.predict(&query(s,PAIRS[0],point(0.375),0.125));
    assert_eq!(exact.value["status"],"projected");
    assert_eq!(band(&exact.value["resistance_ohm"]),[0.,0.]);
    assert_eq!(band(&exact.value["triple_s"]),[0.875,0.875]);

    // The two real dyadic inputs sum halfway between binary64s. In the first
    // case ordinary '+' rounded UP; blindly using that rounded sum admits a
    // strictly superadditive calibration. In the second case it rounded DOWN.
    let u=f64::EPSILON/2.;
    for (b,status) in [(3.*u,"pair_above_additive"),(5.*u,"projected")] {
        let p=1.+b;
        let f=run.predict(&query([1.,b,0.25].map(point),PAIRS[0],point(p),0.125));
        assert_eq!(f.value["status"],status);
        if status=="projected" {assert!(band(&f.value["resistance_ohm"])[0]>0.);}
    }

    for (s,p,status) in [
        ([0.125,0.25,0.5],0.25,"pair_not_above_singles"),
        ([0.125,0.25,0.5],0.376,"pair_above_additive"),
        ([0.75,0.75,1.5],1.,"third_branch_pole"), // exactly R*c=1
        ([0.75,0.75,1.75],1.,"third_branch_pole"),
        ([0.125,0.25,0.],0.32,"nonpositive_conductance"),
        ([0.125,0.25,0.5],-0.1,"nonpositive_conductance"),
    ] {
        let f=run.predict(&query(s.map(point),PAIRS[0],point(p),0.125));
        assert_eq!(f.value["status"],status);
        assert!(f.value["triple_s"].is_null());
    }
    // A physically admissible midpoint cannot rescue an inadmissible hard box.
    for (idx,bounds,status) in [
        (0,[0.245,0.27],"pair_not_above_singles"),
        (0,[0.36,0.38],"pair_above_additive"),
        (2,[1.4,1.55],"third_branch_pole"),
    ] {
        let mut q=if idx==2 {query([0.75,0.75,1.45].map(point),PAIRS[0],point(1.),0.125)}
                  else {query(s,PAIRS[0],point(0.375),0.125)};
        if idx==2 {q["singles_s"][2]=json!(bounds);} else {q["pair_s"]=json!(bounds);}
        let f=run.predict(&q); assert_eq!(f.value["status"],status);
        assert!(f.value["triple_s"].is_null());
    }
}

#[test]
fn a_disjoint_nontuning_pair_withholds_authority_but_never_refits_the_issue() {
    let run=Runner::new(); let g=[0.002,0.003,0.005]; let r=100.;
    let f=run.predict(&from_intrinsic(g,r,[0,1],-0.125));
    let good=run.compare(&f,[0,2],Some(point(lead(g[0]+g[2],r))),true);
    assert_eq!(good["target_authority"],"conditional_not_contradicted");
    // A plausible passive pair under a different lead; never feed it back.
    let bad=run.compare(&f,[0,2],Some(point(lead(g[0]+g[2],r+70.))),true);
    assert_eq!(bad["relation"],"disjoint");
    assert_eq!(bad["target_authority"],"withheld_pair_contradiction");
    assert_eq!(run.compare(&f,[0,2],None,true)["target_authority"],"hold_unvalidated");
    assert_eq!(run.compare(&f,[0,2],Some(point(lead(g[0]+g[2],r))),false)["target_authority"],
        "hold_unvalidated");
    covers(&f.value["resistance_ohm"],100.); covers(&f.value["triple_s"],0.005);
}

#[test]
fn one_independent_pair_passes_a_passive_nested_topology_whose_triple_is_wrong() {
    let run=Runner::new();
    // All intrinsic branches are 1 mS. A/B alone share a 500-ohm intermediate
    // lead and all three share a separate 100-ohm lead. A+C and B+C have
    // indistinguishable terminal values; A+B explicitly excites the hidden path.
    let terminal=|active:[bool;3]| {
        let ab=active[..2].iter().filter(|&&x|x).count() as f64 * 0.001;
        let c=if active[2] {0.001} else {0.};
        lead(lead(ab,500.)+c,100.)
    };
    let singles=[[true,false,false],[false,true,false],[false,false,true]].map(terminal);
    let ac=terminal([true,false,true]);
    let f=run.predict(&query(singles.map(|s|radius(s,1e-14)),[0,2],radius(ac,1e-14),0.125));
    assert_eq!(f.value["status"],"projected");
    assert_eq!(f.value["calibration_pair"],json!([0,2]));
    let bc=run.compare(&f,[1,2],Some(point(terminal([false,true,true]))),true);
    assert_eq!(bc["target_authority"],"conditional_not_contradicted");
    let ab=run.compare(&f,[0,1],Some(point(terminal([true,true,false]))),true);
    assert_eq!(ab["target_authority"],"withheld_pair_contradiction");
    covers(&f.value["triple_s"],70./37.*1e-3);
    let actual=terminal([true,true,true]);
    close(actual,5./3.*1e-3,1e-18);
    assert!(actual<band(&f.value["triple_s"])[0]);
    close((70./37.*1e-3/actual-1.)*100.,13.51351351351351,1e-12);
}

#[test]
fn equal_branch_count_model_depends_on_an_independent_blank() {
    let run=Runner::new(); let q=1./1_048_576.;  // exact current-unit scale, in A
    // I_n = b + 60*n/(1 + 0.5*n) current units. No triple in either query.
    let (s,d)=(point(45.*q),point(65.*q));
    let known=run.count(s,d,Some(point(5.*q)));
    assert_eq!(known["status"],"bounded_background");
    assert_eq!(known["attained"],json!([true,true]));
    covers(&known["triple_a"],77.*q);
    let [lo,hi]=band(&known["triple_a"]);
    assert!((hi-lo)/q<1e-9);
    covers(&known["additive_a"],85.*q); // affine-in-count extrapolation, 2D-U
    let unknown=run.count(s,d,None);
    assert_eq!(unknown["status"],"unknown_background_envelope");
    assert_eq!(unknown["attained"],json!([false,true]));
    covers(&unknown["triple_a"],77.*q);
    let [lo,hi]=band(&unknown["triple_a"]);
    close(lo/q,65.+20./3.,1e-9); close(hi/q,85.,1e-9);
}
