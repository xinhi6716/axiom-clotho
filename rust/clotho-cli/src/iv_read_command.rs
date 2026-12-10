//! Fit on a declared calibration roster, predict without labels, then score separately.
use super::{create_file, iv_read_score::{score_read_rows, ReadScoreBounds, ReadScoreRow},
    repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_current_envelope::{enclose_current, score_current},
    iv_read_calibration::{fit_read_radius, read_bounds, ReadRadius, ReadResidualRow},
    iv_read_plan::{IvReadPlan, ReadCoordinate}, iv_read_projection::project_current_read,
    iv_shape_basis::canonical_shape_id, iv_tube_rank::{calibrate_tube, GroupScore},
};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::Path};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Design {
    model_id: String, grid: Vec<(String, f64)>, voltage_v: Vec<f64>,
    scale_a: f64, residual_scales: Vec<f64>, alpha: [u64; 2],
}
impl Design {
    fn validate(&self) -> Result<Vec<ReadCoordinate>> {
        let mut seen = BTreeSet::new();
        if self.model_id.len() != 64 || !self.model_id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || !(2..=1024).contains(&self.grid.len()) || !(1..=32).contains(&self.voltage_v.len())
            || !self.scale_a.is_finite() || self.scale_a <= 0.0
            || self.alpha[0] == 0 || self.alpha[0] >= self.alpha[1]
            || self.residual_scales.len() != 3*self.voltage_v.len()
            || self.residual_scales.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || self.grid.iter().any(|(b,v)| !canonical_shape_id(b) || !v.is_finite()
                || !seen.insert((b, if *v == 0.0 {0} else {v.to_bits()}))) {
            return Err("Invalid frozen read design".into());
        }
        Ok(IvReadPlan {voltage_v:self.voltage_v.clone()}.locate(&self.grid)?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit { schema_version: String, design: Design, rows: Vec<CalRow> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalRow { group_id: String, device_id: String, predicted_a: Vec<f64>, observed_a: Vec<f64> }
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema_version: String, design: Design, group_count: usize, rank: usize,
    paired: Option<f64>, physical: Option<f64>, matched: Option<f64>, full: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema_version: String, model_id: String, grid: Vec<(String, f64)>, rows: Vec<QueryRow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryRow { device_id: String, predicted_a: Vec<Option<f64>> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score { schema_version: String, rows: Vec<ReadScoreRow> }

fn budget(n: usize, m: usize) -> Result<()> {
    if !(1..=4096).contains(&n) || n*m > 150_000 { return Err("Read roster outside budget".into()); }
    Ok(())
}
fn quantities(v: &[f64], c: &[ReadCoordinate]) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(3*c.len());
    for k in c {
        let u = v[k.up_index]*1e6;
        let d = v[k.down_index]*1e6;
        out.extend(project_current_read(k.voltage_v,u,d,[u,u],[d,d])?.point);
    }
    Ok(out)
}
fn fit(req: Fit) -> Result<Artifact> {
    if req.schema_version != "clotho.iv_read_fit.v1" { return Err("Unknown read calibration schema".into()); }
    let coords = req.design.validate()?;
    let m = req.design.grid.len();
    budget(req.rows.len(), m)?;
    let mut ids = BTreeSet::new();
    let mut pairs = Vec::new();
    let mut power_rows = Vec::new();
    let powers = |v: &[f64]| v.iter().enumerate().filter_map(|(i,x)| (i%3!=0).then_some(*x)).collect::<Vec<_>>();
    let mut slots: BTreeMap<String, (Vec<Option<f64>>,Vec<Option<f64>>)> = BTreeMap::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id) || !canonical_shape_id(&r.group_id) || !ids.insert(r.device_id)
            || r.predicted_a.len() != m || r.observed_a.len() != m {
            return Err("Invalid calibration group, duplicate device, or mismatched grid length".into());
        }
        let all = r.predicted_a.iter().zip(&r.observed_a)
            .map(|(&p,&o)| score_current(p,o,req.design.scale_a).map(Some))
            .collect::<std::result::Result<Vec<_>,String>>()?;
        let (matched, full) = slots.entry(r.group_id.clone()).or_default();
        for k in &coords { matched.extend([all[k.up_index],all[k.down_index]]); }
        full.extend(all);
        let point = quantities(&r.predicted_a,&coords)?;
        let observed = quantities(&r.observed_a,&coords)?;
        power_rows.push(ReadResidualRow{group:r.group_id.clone(),point:powers(&point),observed:powers(&observed)});
        pairs.push(ReadResidualRow{group:r.group_id,point,observed});
    }
    let [a,b] = req.design.alpha;
    let paired = fit_read_radius(&pairs,&req.design.residual_scales,[a,b])?;
    let physical = fit_read_radius(&power_rows,&powers(&req.design.residual_scales),[a,b])?;
    let rank_current = |matched: bool| {
        let scores:Vec<_> = slots.iter().map(|(g,(m,f))| GroupScore{group_id:g.clone(),
            scores:if matched {m.clone()} else {f.clone()}}).collect();
        calibrate_tube(&scores,a,b)
    };
    Ok(Artifact {schema_version:"clotho.iv_read_artifact.v1".into(), design:req.design,
        group_count:paired.group_count,rank:paired.rank,paired:paired.radius,physical:physical.radius,
        matched:rank_current(true)?.radius,full:rank_current(false)?.radius})
}
fn cartesian(v: &[f64], coords: &[ReadCoordinate], scale: f64, radius: Option<f64>) -> Result<Option<ReadScoreBounds>> {
    let Some(q) = radius else { return Ok(None) };
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for k in coords {
        let u = v[k.up_index];
        let d = v[k.down_index];
        let p = project_current_read(k.voltage_v,u*1e6,d*1e6,
            enclose_current(u,scale,q)?.map(|x| x*1e6),
            enclose_current(d,scale,q)?.map(|x| x*1e6))?;
        lower.extend(p.lower);
        upper.extend(p.upper);
    }
    Ok(Some(ReadScoreBounds{lower,upper}))
}
fn predict(m: Artifact, req: Query) -> Result<serde_json::Value> {
    if m.schema_version != "clotho.iv_read_artifact.v1" || req.schema_version != "clotho.iv_read_query.v1"
        || m.design.model_id != req.model_id || !super::iv_shape_command::same_grid(&m.design.grid,&req.grid) {
        return Err("Read query must bind the frozen model ID and ordered grid".into());
    }
    let coords = m.design.validate()?;
    budget(req.rows.len(),m.design.grid.len())?;
    let [a,b] = m.design.alpha.map(u128::from);
    let numerator = (m.group_count as u128 + 1) * (b - a);
    let expected_rank = numerator / b + u128::from(numerator % b != 0);
    if !(1..=4096).contains(&m.group_count) || expected_rank != m.rank as u128 ||
        [m.paired,m.physical,m.matched,m.full].into_iter().any(|q| q.is_some() != (m.rank <= m.group_count)
             || q.is_some_and(|x| !x.is_finite() || x < 0.0)) ||
        m.matched.zip(m.full).is_some_and(|(v,w)| v>w) ||
        m.physical.zip(m.paired).is_some_and(|(v,w)| v>w) {
        return Err("Invalid read artifact rank or radius".into());
    }
    let mut ids = BTreeSet::new();
    let mut rows = Vec::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id) || !ids.insert(r.device_id.clone()) ||
            r.predicted_a.len() != m.design.grid.len() || r.predicted_a.iter().flatten().any(|x| !x.is_finite()) {
            return Err("Invalid or duplicate query device or currents".into());
        }
        if coords.iter().any(|k| r.predicted_a[k.up_index].is_none() || r.predicted_a[k.down_index].is_none()) {
            rows.push(serde_json::json!({"device_id":r.device_id,"point":null,
                "paired":null,"physical":null,"matched":null,"full":null,"status":"HOLD_MISSING_READ_KNOT"}));
            continue;
        }
        let current: Vec<_> = r.predicted_a.into_iter().map(|x| x.unwrap_or(0.0)).collect();
        let point = quantities(&current,&coords)?;
        let q = ReadRadius{group_count:m.group_count,rank:m.rank,radius:m.paired};
        let paired = read_bounds(&point,&m.design.residual_scales,&q)?.map(|(lower,upper)| ReadScoreBounds{lower,upper});
        let physical = if let Some(q) = m.physical {
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            for (i,k) in coords.iter().enumerate() {
                let j = 3*i;
                let du = q*m.design.residual_scales[j+1];
                let dd = q*m.design.residual_scales[j+2];
                let dg = (du+dd)/k.voltage_v;
                for n in 0..3 {
                    let delta = [dg,du,dd][n];
                    let (lo,hi) = (point[j+n]-delta,point[j+n]+delta);
                    if !lo.is_finite() || !hi.is_finite() || !(hi-lo).is_finite() {
                        return Err("Linear current projection overflow".into());
                    }
                    lower.push(lo); upper.push(hi);
                }
            }
            Some(ReadScoreBounds{lower,upper})
        } else { None };
        let matched = cartesian(&current,&coords,m.design.scale_a,m.matched)?;
        let full = cartesian(&current,&coords,m.design.scale_a,m.full)?;
        rows.push(serde_json::json!({"device_id":r.device_id,"point":point,"paired":paired,"physical":physical,
            "matched":matched,"full":full,"status":if m.paired.is_some() {"FINITE"} else {"HOLD_RANK"}}));
    }
    Ok(serde_json::json!({"schema_version":"clotho.iv_read_prediction.v1","model_id":req.model_id,
        "voltage_v":m.design.voltage_v,"per_voltage_axes":["signed_down_minus_up_ua",
        "signed_up_terminal_power_uw","signed_down_terminal_power_uw"],"rows":rows}))
}
pub(super) fn run(opts:&HashMap<String,String>, cmd:&str) -> Result<()> {
    if opts.keys().any(|k| k != "--out" && k != "--input" && !(cmd == "predict-iv-read" && k == "--artifact")) {
        return Err("Unknown read option".into());
    }
    let out = required(opts,"--out")?;
    let input = Path::new(required(opts,"--input")?);
    let value = match cmd {
        "fit-iv-read" => serde_json::to_value(fit(read_json(input)?)?)?,
        "predict-iv-read" => predict(read_json(Path::new(required(opts,"--artifact")?))?,read_json(input)?)?,
        "score-iv-read" => {
            let s: Score = read_json(input)?;
            if s.schema_version != "clotho.iv_read_score.v1" || !(1..=20_000).contains(&s.rows.len())
                || s.rows.iter().any(|r| !canonical_shape_id(&r.physical_group)
                    || r.observed.is_empty() || r.observed.len() > 96 || r.observed.len()%3 != 0) {
                return Err("Invalid read score roster".into());
            }
            serde_json::to_value(score_read_rows(&s.rows)?)?
        }
        _ => return Err("Unknown read command".into()),
    };
    create_file(Path::new(out),&serde_json::to_vec_pretty(&value)?)
}
