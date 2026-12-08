//! Paired coupon planning and separate calibration via exact issued bytes.
use super::{
    create_file, iv_offset_coupon_command::{good_device, source_traces, Device, Trace},
    numeric_json::reject_numeric_underflow, repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::{
    iv_interval_partition::PartitionStatus,
    iv_inverse_offset_coupon::plan_offset_coupons,
    iv_inverse_offset_forward::CurrentBound,
    iv_inverse_offset_pair::{build_offset_coupon_pairs, OffsetCouponPairSpec},
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_offset_abba_observation::{reduce_abba_observation, AbbaStatus},
    iv_offset_coupon_condition::{condition_offset_coupon, CouponCondition, CouponConditionStatus, CouponLeaf},
    iv_offset_coupon_contrast::{coupon_contrast, ContrastNuisance},
    iv_offset_coupon_design::{rank_coupon_designs, CouponDesignPoint, CouponDesignScore, CouponDesignStatus},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::{HashMap, HashSet}, fs::File, io::Read, path::Path};

const SCHEMA: &str = "clotho.iv-paired-offset-coupon-issued.v1";
const MAX_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Pair { id: String, active: String, reference: String }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    delta_um: [f64; 2],
    rs_ohm: [f64; 2],
    max_depth: u8,
    max_leaves: usize,
    densities_a_per_um2: Vec<f64>,
    traces: Vec<Trace>,
    target: Device,
    coupons: Vec<Device>,
    pairs: Vec<Pair>,
    gain: [f64; 2],
    residue_a: CurrentBound,
    error_a: f64,
    criterion_target_ordinal: usize,
    registered_pair: Option<String>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Rank {
    id: String,
    status: String,
    compatible_pairs: usize,
    worst_target_a: Option<[f64; 2]>,
    worst_cells: Option<[usize; 2]>,
}
impl From<&CouponDesignScore> for Rank {
    fn from(r: &CouponDesignScore) -> Self {
        Self { id:r.id.clone(), status:match r.status {
            CouponDesignStatus::Finite=>"finite",
            CouponDesignStatus::Unbounded=>"unbounded",
            CouponDesignStatus::NoCells=>"no_training_leaves",
        }.into(), compatible_pairs:r.compatible_pairs,
        worst_target_a:r.worst_target_a,worst_cells:r.worst_cells }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cell { delta_um: [f64; 2], retained: bool }

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Leaf {
    cell: usize,
    active_a: CurrentBound,
    reference_a: CurrentBound,
    contrast_a: CurrentBound,
    target_a: Vec<CurrentBound>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Prior { current_union_a: Vec<CurrentBound>, current_hull_a: Option<CurrentBound> }

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema: String,
    target: Device,
    coupons: Vec<Device>,
    pairs: Vec<Pair>,
    selected_pair: Option<Pair>,
    selection_mode: String,
    gain: [f64; 2],
    residue_a: CurrentBound,
    planned_error_a: f64,
    criterion_target_ordinal: usize,
    cells: Vec<Cell>,
    leaves: Vec<Leaf>,
    prior_target: Vec<Prior>,
    pair_rank: Vec<Rank>,
    best_ids: Vec<String>,
    scope: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Abba { times: [f64; 4], readings_a: [Option<[f64; 2]>; 4] }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    prediction_sha256: String,
    pair_id: String,
    contrast_a: Option<[f64; 2]>,
    abba: Option<Abba>,
}

fn ordered([a,b]: [f64;2]) -> bool { a.is_finite() && b.is_finite() && a <= b }

fn roster<'a>(target: &Device, coupons: &'a [Device], pairs: &'a [Pair]) -> Result<Vec<OffsetCouponPairSpec<'a>>> {
    if !good_device(target) || !(2..=16).contains(&coupons.len()) || !(1..=16).contains(&pairs.len()) {
        return Err("Invalid paired coupon or held target roster".into());
    }
    let mut lookup = HashMap::new();
    for (j, d) in coupons.iter().enumerate() {
        if !good_device(d) || d.id == target.id || d.query_voltage_v.len()!=1 || lookup.insert(d.id.as_str(),j).is_some() {
            return Err("Invalid or duplicate registered coupon device".into());
        }
    }
    let mut ids = HashSet::new();
    let mut roles = HashSet::new();
    pairs.iter().map(|p| {
        let a = *lookup.get(p.active.as_str()).ok_or("Unknown active device")?;
        let b = *lookup.get(p.reference.as_str()).ok_or("Unknown reference device")?;
        if p.id.trim().is_empty() || p.id.len()>128 || !ids.insert(&p.id) || a==b || !roles.insert((a,b))
            || coupons[a].query_voltage_v != coupons[b].query_voltage_v
        {
            return Err("Invalid pair ID, role, duplication, or bias alignment".into());
        }
        Ok(OffsetCouponPairSpec {id:&p.id,active:a,reference:b})
    }).collect()
}

fn plan(p: Plan) -> Result<Issued> {
    if p.schema != "clotho.iv-paired-offset-coupon-plan.v1" {
        return Err("Unknown paired coupon plan schema".into());
    }
    if p.registered_pair.as_ref().is_some_and(|id| !p.pairs.iter().any(|x| &x.id == id)) {
        return Err("Explicit paired coupon not among the registered candidates".into());
    }
    let specs = roster(&p.target,&p.coupons,&p.pairs)?;
    let data = source_traces(p.traces);
    let inputs: Vec<_> = p.coupons.iter().map(Device::as_input).collect();
    let prior = plan_offset_coupons(&data,&p.densities_a_per_um2,InverseOffsetConfig {
        delta_um:p.delta_um,rs_ohm:p.rs_ohm,max_depth:p.max_depth,max_leaves:p.max_leaves,
    }, p.target.as_input(),&inputs,p.error_a,p.criterion_target_ordinal)?;
    let paired = build_offset_coupon_pairs(&prior,&specs,ContrastNuisance{gain:p.gain,residue_a:p.residue_a},
                                           p.error_a,p.criterion_target_ordinal)?;
    let best_ids = paired.designs.best_ids;
    let nominated = p.registered_pair.as_ref().or_else(|| best_ids.first());
    let selected_pair = nominated.and_then(|n| p.pairs.iter().find(|x| &x.id==n)).cloned();
    let leaves = if let Some(ref selected) = selected_pair {
        paired.pairs.into_iter().find(|x| x.id==selected.id).ok_or("Frozen pair missing")?
            .leaves.into_iter().map(|l| Leaf {
                cell:l.linked.cell,active_a:l.active_a,reference_a:l.reference_a,
                contrast_a:l.linked.coupon_a[0],target_a:l.linked.target_a,
            }).collect()
    } else { Vec::new() };
    let cells = prior.search().cells.iter().map(|c| Cell {delta_um:c.bounds,retained:c.status!=PartitionStatus::Excluded}).collect();
    let prior_target = prior.target().iter().map(|r| Prior {
        current_union_a:r.current_union_a.clone(),current_hull_a:r.current_hull_a,
    }).collect();
    Ok(Issued {
        schema:SCHEMA.into(),target:p.target,coupons:p.coupons,pairs:p.pairs,selected_pair,
        selection_mode: if p.registered_pair.is_some() {"pinned_before_read"}
            else if nominated.is_some() {"finite_minimax"} else {"hold_no_finite_choice"}.into(),
        gain:p.gain,residue_a:p.residue_a,planned_error_a:p.error_a,criterion_target_ordinal:p.criterion_target_ordinal,
        cells,leaves,prior_target,pair_rank:paired.designs.ranked.iter().map(Rank::from).collect(),best_ids,
        scope:"Predeclared active minus reference. Gains are common and strictly positive. A common additive offset cancels; independent coupon-path error or uncancelled drift must be included in the declared differential residue AFTER gain. Residue null wings are unbounded. Per-cell marginal boxes are conservative, not joint feasibility. No held target outcomes are used.".into(),
    })
}

fn check_assignment(p: &Issued, chosen: &Pair) -> Result<()> {
    roster(&p.target,&p.coupons,&p.pairs)?;
    let mut ids=HashSet::new();
    if p.pairs.len()!=p.pair_rank.len() || !p.pairs.contains(chosen)
        || !p.pair_rank.iter().all(|r| ids.insert(&r.id)
            && p.pairs.iter().any(|p| p.id==r.id)
            && match r.status.as_str() {
                "finite"=>r.worst_target_a.is_some_and(ordered)&&r.worst_cells.is_some(),
                "unbounded"=>r.worst_target_a.is_none()&&r.worst_cells.is_some(),
                "no_training_leaves"=>r.compatible_pairs==0&&r.worst_target_a.is_none()&&r.worst_cells.is_none(),
                _=>false,
            })
        || p.best_ids.windows(2).any(|w| w[0]>=w[1])
        || !p.best_ids.iter().all(|id| p.pair_rank.iter().any(|r| r.status=="finite"&&&r.id==id))
        || !match p.selection_mode.as_str() {
            "pinned_before_read"=>true,
            "finite_minimax"=>p.best_ids.first()==Some(&chosen.id)
                && p.pair_rank.first().map(|r| &r.id)==Some(&chosen.id),
            _=>false,
        }
    {
        return Err("Selected identities do not agree with the issued ranking".into());
    }
    Ok(())
}

fn cell_forecast(x: &CouponCondition) -> Vec<Value> {
    x.target.iter().map(|t| json!({
        "current_union_a":t.union_a,"current_hull_a":t.hull_a,"component_cells":t.component_cells,
    })).collect()
}
fn reduction(h: Observation) -> Result<(&'static str, Option<[f64; 2]>, Vec<usize>, Option<bool>)> {
    match (h.contrast_a, h.abba) {
        (Some(_),Some(_))=>Err("Specify one certified contrast or one timed ABBA block, not both".into()),
        (None,None)=>Ok(("no_observation",None,Vec::new(),None)),
        (Some(c),None) if ordered(c)=>Ok(("supplied_contrast",Some(c),Vec::new(),None)),
        (Some(_),None)=>Err("Invalid supplied closed contrast".into()),
        (None,Some(a))=>{
            let r=reduce_abba_observation(a.times,a.readings_a)?;
            let (kind,d)=match (r.status,r.contrast_a) {
                (AbbaStatus::Bounded,Some([Some(l),Some(u)]))=>("balanced_abba",Some([l,u])),
                (AbbaStatus::Bounded,_)=>("hold_unbounded_abba_contrast",None),
                (AbbaStatus::MissingReadings,_)=>("hold_missing_abba_readings",None),
                (AbbaStatus::UnbalancedTimes,_)=>("hold_unbalanced_abba_times",None),
            };
            Ok((kind,d,r.missing_ordinals,Some(r.balanced)))
        },
    }
}

fn condition(p: Issued, h: Observation, digest: String) -> Result<Value> {
    let chosen=p.selected_pair.as_ref().ok_or("No pair selected before measurement")?;
    let knots=p.target.query_voltage_v.len();
    if p.schema!=SCHEMA || h.schema!="clotho.iv-paired-offset-coupon-observation.v1"
        || h.prediction_sha256!=digest || h.pair_id!=chosen.id || p.criterion_target_ordinal>=knots
        || !p.planned_error_a.is_finite() || p.planned_error_a<0. || !(1..=2048).contains(&p.cells.len())
    {
        return Err("Invalid, stale, or misaligned paired coupon evidence".into());
    }
    check_assignment(&p,chosen)?;
    let nuisance=ContrastNuisance{gain:p.gain,residue_a:p.residue_a};
    coupon_contrast([None,None],[None,None],nuisance)?;
    let (read_status,observed,missing_ordinals,abba_balanced)=reduction(h)?;
    for (i,c) in p.cells.iter().enumerate() {
        if !ordered(c.delta_um) || (p.cells.len()>1&&c.delta_um[0]==c.delta_um[1])
            || (i>0&&p.cells[i-1].delta_um[1]!=c.delta_um[0])
        {
            return Err("Malformed closed partition".into());
        }
    }
    if !p.leaves.iter().map(|v| v.cell).eq(p.cells.iter().enumerate().filter_map(|(i,c)| c.retained.then_some(i))) {
        return Err("Issued paired leaves must exactly match training survivors".into());
    }
    let mut leaves=Vec::new();
    for v in p.leaves {
        let contrast=coupon_contrast(v.active_a,v.reference_a,nuisance)?;
        if contrast!=v.contrast_a {return Err("Issued contrast is not reproducible from its active and reference bounds".into());}
        leaves.push(CouponLeaf {cell:v.cell,coupon_a:vec![contrast],target_a:v.target_a});
    }
    let before=condition_offset_coupon(&leaves,&[None],knots)?;
    if p.prior_target.len()!=knots || !p.prior_target.iter().zip(&before.target).all(|(r,b)|
        r.current_union_a==b.union_a&&r.current_hull_a==b.hull_a)
    {
        return Err("Issued target summary disagrees with its prior boxes".into());
    }
    let ids: Vec<_>=leaves.iter().map(|l| l.cell).collect();
    let at: Vec<_>=leaves.iter().map(|l| l.target_a[p.criterion_target_ordinal]).collect();
    let expect=rank_coupon_designs(&ids,&at,&[CouponDesignPoint {
        id:chosen.id.clone(), error_a:p.planned_error_a,coupon_a:leaves.iter().map(|l| l.coupon_a[0]).collect(),
    }])?;
    if p.pair_rank.iter().find(|r| r.id==chosen.id)!=Some(&Rank::from(&expect.ranked[0])) {
        return Err("Issued selected design certificate disagrees with its leaf boxes".into());
    }
    let after=condition_offset_coupon(&leaves,&[observed],knots)?;
    let kind=match after.status {
        CouponConditionStatus::NoTrainingLeaves=>"no_training_leaves",
        CouponConditionStatus::Unobserved=>"unobserved",
        CouponConditionStatus::AllContradicted=>"all_contradicted",
        CouponConditionStatus::RetainedUnbounded=>"retained_unbounded_contrast",
        CouponConditionStatus::RetainedFinite=>"retained_finite_contrast",
    };
    Ok(json!({
        "schema":"clotho.iv-paired-offset-coupon-conditioned.v1","prediction_sha256":digest,"pair_id":chosen.id,
        "target":p.target,"status":kind,"observation_status":read_status,"missing_abba_ordinals":missing_ordinals,"abba_time_balanced":abba_balanced,
        "observed_contrast_a":observed,"prior_cells":before.surviving_cells,"surviving_cells":after.surviving_cells,
        "fully_bounded_contrast_cells":after.fully_bounded_cells,"first_disjoint_contrast":after.first_disjoint,
        "prior_target":cell_forecast(&before),"conditioned_target":cell_forecast(&after),
        "scope":"Condition only on the auxiliary contrast, never target labels. Time-balanced ABBA removes a common affine time drift under stable device responses and common gain, not nonlinear drift, state change or coupon-specific leads. Supplied data attest timing/identity and actual residual error; the digest is not a timestamp."
    }))
}

fn read_issued(p: &Path) -> Result<(Issued,String)> {
    if !p.metadata()?.is_file(){return Err("Paired issue must be a regular file".into());}
    let f=File::open(p)?;
    if !f.metadata()?.is_file(){return Err("Paired issue must be a regular file".into());}
    let mut bytes=Vec::new();
    f.take(MAX_BYTES+1).read_to_end(&mut bytes)?;
    if bytes.len() as u64>MAX_BYTES{return Err("Paired issue exceeds 32 MiB".into());}
    reject_numeric_underflow(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?,format!("{:x}",Sha256::digest(&bytes))))
}

pub(super) fn run(opts:&HashMap<String,String>, scoring:bool)->Result<()> {
    if opts.keys().any(|k| k!="--input"&&k!="--out"&&(!scoring||k!="--prediction")){
        return Err("Unknown paired coupon option".into());
    }
    let input=Path::new(required(opts,"--input")?);
    let out=Path::new(required(opts,"--out")?);
    let bytes=if scoring {
        let (p,digest)=read_issued(Path::new(required(opts,"--prediction")?))?;
        serde_json::to_vec(&condition(p,read_json(input)?,digest)?)?
    }else{
        serde_json::to_vec(&plan(read_json(input)?)?)?
    };
    if bytes.len() as u64>MAX_BYTES{return Err("Paired coupon output exceeds 32 MiB".into());}
    create_file(out,&bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DensityOption { id:String, density_a_per_um2:f64 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DensityRequest {
    schema:String,
    target_voltage_v:f64,
    prior_current_a:[f64;2],
    fixed_effective_area_um2:f64,
    candidates:Vec<DensityOption>,
}

pub(super) fn run_density(opts:&HashMap<String,String>)->Result<()> {
    use clotho_core::iv_inverse_density_probe::{rank_density_probes,CutLocation,DensityProbeCandidate};
    if opts.keys().any(|k| k!="--input"&&k!="--out"){return Err("Unknown inverse density option".into());}
    let q: DensityRequest=read_json(Path::new(required(opts,"--input")?))?;
    if q.schema!="clotho.iv-inverse-density-probe-request.v1" || !q.target_voltage_v.is_finite() {
        return Err("Invalid density probe schema or target voltage".into());
    }
    let probes:Vec<_>=q.candidates.into_iter().map(|d| DensityProbeCandidate {
        id:d.id,density:d.density_a_per_um2,
    }).collect();
    let r=rank_density_probes(q.prior_current_a,q.fixed_effective_area_um2,&probes)?;
    let ranked:Vec<_>=r.ranked.into_iter().map(|c| json!({
        "id":c.id,"density_a_per_um2":c.density,"current_cut_a":c.current_cut,
        "left_width_a":c.left_width,"right_width_a":c.right_width,"worst_width_a":c.worst_width,
        "exact_bisector":c.is_exact_bisector,"cut_location":match c.location {
            CutLocation::Below=>"below",CutLocation::AtLower=>"lower_boundary",CutLocation::Interior=>"interior",
            CutLocation::AtUpper=>"upper_boundary",CutLocation::Above=>"above",CutLocation::AtSingleton=>"singleton",
        },
    })).collect();
    let out=json!({
        "schema":"clotho.iv-inverse-density-probe-report.v1","target_voltage_v":q.target_voltage_v,
        "prior_current_a":q.prior_current_a,"fixed_effective_area_um2":q.fixed_effective_area_um2,
        "ranked":ranked,"best_ids":r.best_ids,
        "scope":"Target-directed scalar inverse design assuming known positive area and a noiseless sign/equality comparison on the same strictly increasing branch. Exact ranks use products and widths before outward binary64 display. Do not use this rank as a noisy or geometry-uncertain guarantee."
    });
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&out)?)
}
