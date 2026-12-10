//! Finite acquired first-hit sensitivity under a declared single positive gain.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_shape_basis::canonical_shape_id,iv_shared_scale_first::FirstScaleCell,
    iv_shared_scale_support::{make_scale_support,SharedScaleSupport}};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query{schema_version:String,rows:Vec<Row>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row{device_id:String,factor:[f64;2],threshold_a:[f64;2],currents_a:[Vec<f64>;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score{schema_version:String,rows:Vec<Observed>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed{query:Row,group_id:String,observed:[Option<usize>;2]}
#[derive(Serialize)]
struct Cell{
    lower:[f64;2],upper:[f64;2],lower_closed:bool,upper_closed:bool,event:Option<usize>,
}
impl From<&FirstScaleCell> for Cell{
    fn from(c:&FirstScaleCell)->Self{
        Self{lower:[c.lower.numerator(),c.lower.denominator()],upper:[c.upper.numerator(),c.upper.denominator()],
            lower_closed:c.lower_closed,upper_closed:c.upper_closed,event:c.event}
    }
}
fn checked(row:&Row)->Result<SharedScaleSupport>{
    if !canonical_shape_id(&row.device_id){return Err("Invalid shared scale device identity".into());}
    Ok(make_scale_support([&row.currents_a[0],&row.currents_a[1]],row.threshold_a,row.factor)?)
}
fn roster(r:impl IntoIterator<Item=usize>,n:usize)->Result<()>{
    if !(1..=4096).contains(&n)||r.into_iter().sum::<usize>()>150_000{
        return Err("Shared-scale roster outside budget".into());
    }
    Ok(())
}
fn compare(q:Query)->Result<serde_json::Value>{
    if q.schema_version!="clotho.iv_shared_scale_query.v1"{return Err("Unknown shared scale query schema".into());}
    roster(q.rows.iter().map(|r|r.currents_a[0].len()+r.currents_a[1].len()),q.rows.len())?;
    let mut ids=BTreeSet::new();
    let mut rows=Vec::new();
    for r in q.rows {
        if !ids.insert(r.device_id.clone()){return Err("Duplicate shared scale device".into());}
        let a=checked(&r)?;
        let cells:[_;2]=std::array::from_fn(|i|a.cells[i].iter().map(Cell::from).collect::<Vec<_>>());
        rows.push(serde_json::json!({"device_id":r.device_id,"joint":a.joint,"marginal":a.marginal,
            "independent":a.independent,"cells":cells,"pair_counts":a.sizes()}));
    }
    Ok(serde_json::json!({"schema_version":"clotho.iv_shared_scale_prediction.v1","rows":rows,
        "arm_order":["shared_factor","independent_branches","independent_knots"],
        "null_event":"no_acquired_hit","cell_endpoints":"exact ratios [numerator,denominator]",
        "scope":"deterministic given complete currents and declared positive factor range; not a statistical prediction interval"}))
}
fn score(s:Score)->Result<serde_json::Value>{
    if s.schema_version!="clotho.iv_shared_scale_score.v1"{return Err("Unknown shared scale score schema".into());}
    let n=s.rows.len();
    roster(s.rows.iter().map(|s|s.query.currents_a[0].len()+s.query.currents_a[1].len()),n)?;
    let mut seen=BTreeSet::new();
    let mut results=BTreeMap::<String,Vec<clotho_core::iv_shared_scale_support::ScalePairComparison>>::new();
    for r in s.rows{
        if !canonical_shape_id(&r.group_id)||!seen.insert(r.query.device_id.clone())||
            (0..2).any(|i|r.observed[i].is_some_and(|k|k>=r.query.currents_a[i].len())){
            return Err("Invalid enrolled scale score identity or observed event".into());
        }
        results.entry(r.group_id).or_default().push(checked(&r.query)?.assess(r.observed));
    }
    let g=results.len();
    let mut counts=[0usize;3];let mut singles=[0usize;3];let mut wrong_singles=[0usize;3];
    let mut widths=[0.;3];let mut covers=[0.;3];
    let mut by_group=Vec::new();
    for (group,rows) in results {
        let mut w=[0usize;3];let mut c=[0usize;3];
        for x in &rows{
            for i in 0..3 {
                w[i]+=x.sizes[i];
                c[i]+=usize::from(x.covered[i]);
                singles[i]+=usize::from(x.sizes[i]==1);
                wrong_singles[i]+=usize::from(x.sizes[i]==1&&!x.covered[i]);
            }
        }
        let (mut cw,mut cc)=([0.;3],[0.;3]);
        for i in 0..3{
            counts[i]+=c[i];cw[i]=w[i] as f64/rows.len() as f64;cc[i]=c[i] as f64/rows.len() as f64;
            widths[i]+=cw[i]/g as f64;covers[i]+=cc[i]/g as f64;
        }
        by_group.push(serde_json::json!({"group_id":group,"rows":rows.len(),"mean_support_size":cw,"coverage_rate":cc}));
    }
    Ok(serde_json::json!({"schema_version":"clotho.iv_shared_scale_scores.v1","rows":n,"groups":g,
        "arm_order":["shared_factor","independent_branches","independent_knots"],
        "joint_covered_rows":counts[0],"marginal_covered_rows":counts[1],"independent_covered_rows":counts[2],
        "group_macro_support_size":widths,"group_macro_coverage_rate":covers,"singleton_rows":singles,
        "wrong_singleton_rows":wrong_singles,"by_group":by_group}))
}
pub(super) fn run(opts:&HashMap<String,String>,cmd:&str)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown shared scale option".into());}
    let p=Path::new(required(opts,"--input")?);
    let v=match cmd{
        "compare-iv-shared-scale"=>compare(read_json(p)?)?,
        "score-iv-shared-scale"=>score(read_json(p)?)?,
        _=>return Err("Unknown shared scale command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
