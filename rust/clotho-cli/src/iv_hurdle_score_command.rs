//! Common-log and raw ranked scoring for the same enrolled sampled targets.
use super::{create_file,iv_hurdle_command,iv_pool_command,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_hurdle_scores::score_hurdle,iv_shape_basis::canonical_shape_id};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {schema_version:String,bins:usize,endpoint_id:String,rows:Vec<Row>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {group_id:String,device_id:String,event_id:String,observed:usize,arms:BTreeMap<String,Vec<f64>>}
#[derive(Clone,Default,Serialize)]
struct Summary {nll:f64,rps:f64,first_brier:f64,first_smoothed_nll:f64,tail_joint_smoothed_nll:f64}
impl Summary {
    fn add(&mut self,x:&Self,w:f64) {
        self.nll+=w*x.nll;self.rps+=w*x.rps;self.first_brier+=w*x.first_brier;
        self.first_smoothed_nll+=w*x.first_smoothed_nll;self.tail_joint_smoothed_nll+=w*x.tail_joint_smoothed_nll;
    }
}
#[derive(Clone,Default)]
struct Device {s:Vec<Summary>,n:usize}
#[derive(Serialize)]
struct Arm {name:&'static str,device_equal:Summary,group_equal:Summary,raw_zero_count:usize}
#[derive(Serialize)]
struct Output {schema_version:&'static str,endpoint_id:String,bins:usize,rows:usize,devices:usize,groups:usize,
    initial_observations:usize,no_hit_observations:usize,arms:Vec<Arm>}
fn score(r:Input,names:&[&'static str],schema:&str,result_schema:&'static str)->Result<Output> {
    let mut sums=BTreeMap::<String,BTreeMap<String,Device>>::new();
    let mut groups=BTreeMap::<String,String>::new();let mut events=BTreeSet::new();
    let mut zeros=vec![0;names.len()];let (mut initial,mut no_hit)=(0,0);
    let n=r.rows.len();
    if r.schema_version!=schema||!(1..=20_000).contains(&n)||!(2..=512).contains(&r.bins)||
        !canonical_shape_id(&r.endpoint_id)||n*r.bins*names.len()>2_000_000 {return Err("Unknown or oversized acquired hurdle scoring roster".into());}
    for x in r.rows {
        if ![&x.group_id,&x.device_id,&x.event_id].iter().all(|v|canonical_shape_id(v))||
            !events.insert((x.device_id.clone(),x.event_id))||x.observed>=r.bins||x.arms.len()!=names.len()||
            groups.get(&x.device_id).is_some_and(|g|g!=&x.group_id) {return Err("Unmatched acquisition observation or duplicate/mixed-group event identity".into());}
        groups.insert(x.device_id.clone(),x.group_id.clone());
        initial+=usize::from(x.observed==0); no_hit+=usize::from(x.observed==r.bins-1);
        let device=sums.entry(x.group_id).or_default().entry(x.device_id)
            .or_insert_with(||Device{s:vec![Summary::default();names.len()],n:0});
        device.n+=1;
        for (i,a) in names.iter().enumerate() {
            let p=x.arms.get(*a).filter(|p|p.len()==r.bins).ok_or("Missing paired forecast or changed endpoint bins")?;
            let y=score_hurdle(p,x.observed)?;
            zeros[i]+=usize::from(y.raw_zero);
            device.s[i].add(&Summary{nll:y.nll,rps:y.rps,first_brier:y.first_brier,
                first_smoothed_nll:y.first_smoothed_nll,tail_joint_smoothed_nll:y.tail_joint_smoothed_nll},1.0);
        }
    }
    let g=sums.len();let d=groups.len();
    let arms=names.iter().enumerate().map(|(i,a)|{
        let (mut device_equal,mut group_equal)=(Summary::default(),Summary::default());
        for ds in sums.values() {
            for v in ds.values() {
                device_equal.add(&v.s[i],1.0/(d*v.n) as f64);
                group_equal.add(&v.s[i],1.0/(g*ds.len()*v.n) as f64);
            }
        }
        Arm{name:a,device_equal,group_equal,raw_zero_count:zeros[i]}
    }).collect();
    Ok(Output{schema_version:result_schema,endpoint_id:r.endpoint_id,bins:r.bins,rows:n,devices:d,groups:g,
        initial_observations:initial,no_hit_observations:no_hit,arms})
}
pub(super) fn run(opts:&HashMap<String,String>,pool:bool)->Result<()> {
    if opts.keys().any(|k|!["--input","--out"].contains(&k.as_str())) {return Err("Unknown acquired hurdle scoring option".into());}
    let (names,input,output)=if pool {
        (&iv_pool_command::ARMS[..],"clotho.iv_pool_scoring.v1","clotho.iv_pool_scoring_result.v1")
    } else {(&iv_hurdle_command::ARMS[..],"clotho.iv_hurdle_scoring.v1","clotho.iv_hurdle_scoring_result.v1")};
    let b=serde_json::to_vec(&score(read_json(Path::new(required(opts,"--input")?))?,names,input,output)?)?;
    create_file(Path::new(required(opts,"--out")?),&b)
}
