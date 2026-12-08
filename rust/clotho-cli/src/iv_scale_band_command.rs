//! Fixed waveform discrepancy sensitivity, with prediction separate from scoring.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_shape_basis::canonical_shape_id,
    iv_scale_discrepancy_model::{factor_band_levels,ScaleBandLevel},
    iv_scale_discrepancy_audit::{audit_band_support,first_rescuing_level}};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query{schema_version:String,rows:Vec<Row>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row{device_id:String,factor:[f64;2],threshold_a:[f64;2],currents_a:[Vec<f64>;2],effective_a:Vec<[[f64;2];2]>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score{schema_version:String,rows:Vec<Observed>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed{query:Row,group_id:String,observed:[Option<usize>;2]}
const ARMS:[&str;3]=["shared_factor_with_discrepancy","independent_branch_factors","independent_knot_factors"];

fn budget<'a>(rows:impl Iterator<Item=&'a Row>,n:usize)->Result<()>{
    if !(1..=4096).contains(&n){return Err("No enrolled factor-band rows or count beyond budget".into());}
    let mut sum=0usize;
    for r in rows {
        let a=r.currents_a[0].len();let b=r.currents_a[1].len();
        if !(1..=1024).contains(&a)||!(1..=1024).contains(&b)||!(1..=8).contains(&r.effective_a.len()){
            return Err("Factor-band row request exceeds budget".into());
        }
        sum=sum.checked_add((a+1)*(b+1)*r.effective_a.len()).ok_or("Factor-band batch overflow")?;
        if sum>500_000{return Err("Factor-band batch exceeds pair evaluation budget".into());}
    }
    Ok(())
}
fn checked(r:&Row)->Result<Vec<ScaleBandLevel>>{
    if !canonical_shape_id(&r.device_id){return Err("Invalid factor-band device ID".into());}
    Ok(factor_band_levels([&r.currents_a[0],&r.currents_a[1]],r.threshold_a,r.factor,&r.effective_a)?)
}
fn compare(q:Query)->Result<Value>{
    if q.schema_version!="clotho.iv_scale_band_query.v1"{return Err("Invalid factor-band query schema".into());}
    budget(q.rows.iter(),q.rows.len())?;
    let mut ids=BTreeSet::new();
    let mut rows=Vec::new();
    for r in q.rows{
        if !ids.insert(r.device_id.clone()){return Err("Repeated factor-band query device".into());}
        let levels:Vec<_>=checked(&r)?.into_iter().map(|l|
            json!({"pair_counts":l.pair_counts(),"joint":l.joint,"marginal":l.marginal,"independent":l.independent})).collect();
        rows.push(json!({"device_id":r.device_id,"effective_a":r.effective_a,"levels":levels}));
    }
    Ok(json!({"schema_version":"clotho.iv_scale_band_prediction.v1","arm_order":ARMS,"rows":rows,
        "scope":"exact sensitivity to registered effective binary64 thresholds; not statistical coverage"}))
}
#[derive(Clone,Default)]
struct LevelStats{n:usize,width:[usize;3],covered:[usize;3],single:[usize;3],wrong:[usize;3]}
impl LevelStats{
    fn add(&mut self,l:&ScaleBandLevel,event:[Option<usize>;2]){
        let n=l.pair_counts();let h=l.covers(event);
        self.n+=1;
        for i in 0..3{
            self.width[i]+=n[i];self.covered[i]+=usize::from(h[i]);
            self.single[i]+=usize::from(n[i]==1);self.wrong[i]+=usize::from(n[i]==1&&!h[i]);
        }
    }
}
fn score(s:Score)->Result<Value>{
    if s.schema_version!="clotho.iv_scale_band_score.v1"{return Err("Invalid factor-band score schema".into());}
    let n=s.rows.len();budget(s.rows.iter().map(|r|&r.query),n)?;
    let registered=s.rows[0].query.effective_a.clone();let slots=registered.len();
    let mut ids=BTreeSet::new();
    let mut groups=BTreeMap::<String,Vec<LevelStats>>::new();
    let mut first_rescue_rows=vec![0usize;slots];
    for r in s.rows{
        if !canonical_shape_id(&r.group_id)||!ids.insert(r.query.device_id.clone())||
           r.query.effective_a!=registered || (0..2).any(|i|r.observed[i].is_some_and(|k|k>=r.query.currents_a[i].len())){
            return Err("Invalid factor-band score roster, duplicate row, or different band registration".into());
        }
        let l=checked(&r.query)?;
        let by=groups.entry(r.group_id).or_insert_with(||vec![LevelStats::default();slots]);
        let mut audits=Vec::new();
        for (i,x) in l.iter().enumerate() {
            audits.push(audit_band_support(&l[0].joint,&x.joint,r.observed)?);
            by[i].add(x,r.observed);
        }
        if let Some(k)=first_rescuing_level(&audits)? {first_rescue_rows[k]+=1;}
    }
    let g=groups.len();
    let mut out=Vec::new();
    for i in 0..slots {
        let (mut w,mut c)=([0.;3],[0.;3]);
        let (mut count,mut single,mut wrong)=([0usize;3],[0usize;3],[0usize;3]);
        for v in groups.values(){
            let s=&v[i];
            for j in 0..3{
                w[j]+=s.width[j] as f64/s.n as f64/g as f64;
                c[j]+=s.covered[j] as f64/s.n as f64/g as f64;
                count[j]+=s.covered[j];single[j]+=s.single[j];wrong[j]+=s.wrong[j];
            }
        }
        out.push(json!({"joint_covered_rows":count[0],"marginal_covered_rows":count[1],"independent_covered_rows":count[2],
            "group_macro_support_size":w,"group_macro_coverage_rate":c,"singleton_rows":single,"wrong_singleton_rows":wrong}));
    }
    Ok(json!({"schema_version":"clotho.iv_scale_band_scores.v1","arm_order":ARMS,"rows":n,"groups":g,
        "effective_a":registered,"levels":out,"first_rescue_rows":first_rescue_rows,
        "first_rescue_scope":"retrospective comparison only; no band is chosen for prediction"}))
}
pub(super) fn run(opts:&HashMap<String,String>,cmd:&str)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown factor-band option".into());}
    let p=Path::new(required(opts,"--input")?);
    let v=match cmd{
        "compare-iv-scale-band"=>compare(read_json(p)?)?,
        "score-iv-scale-band"=>score(read_json(p)?)?,
        _=>return Err("Unknown factor-band command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
