//! Compose fitted signed-sinh and branch-local shape artifacts without refitting.
use super::{create_file, iv_shape_command::{read_shape,same_grid,Grid}, repeat_endpoint_command::read_json, required,Result};
use clotho_core::{iv_shape_basis::canonical_shape_id, iv_signed_sinh_inference::SinhBranch};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap}, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Knot { branch:String, voltage:String }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stat { lo:f64,hi:f64,scale:f64,center:f64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    kind:String,beta:Vec<f64>,v0_volts:String,shape_scale:f64,current_scale:f64,
    support:[String;2],feature_stats:Vec<Stat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Branch { branch:String,fit:Option<Fit> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Backbone { schema_version:String,feature_count:usize,grid:Vec<Knot>,branches:Vec<Branch> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query { device_id:String,features:Vec<f64> }
#[derive(Serialize)]
struct Curve {
    device_id:String,baseline_a:Vec<Option<f64>>,current_a:Vec<Option<f64>>,
    baseline_status:Vec<&'static str>,preread_outside_marginal_training_range:Vec<Option<bool>>,
}
#[derive(Serialize)]
struct Response { schema_version:&'static str,grid:Grid,curves:Vec<Curve> }

#[derive(Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
struct Ratio(i64,i64);
impl Ratio {
    fn volts(self)->f64 { self.0 as f64 / self.1 as f64 }
    fn fraction_le(self,other:Self)->bool { (self.0 as i128)*i128::from(other.1)<=(other.0 as i128)*i128::from(self.1) }
}
fn ratio(s:&str)->Result<Ratio> {
    const MAX:i64=1<<53;
    if s.is_empty()||s.len()>36 { return Err("Expected bounded canonical voltage ratio".into()); }
    let (a,b)=s.split_once('/').unwrap_or((s,"1"));
    let n=a.parse::<i64>()?;let d=b.parse::<i64>()?;
    if !(-MAX..=MAX).contains(&n)||!(1..=MAX).contains(&d) {
        return Err("Voltage ratio operands must fit exactly in binary64".into());
    }
    let (mut x,mut y)=(n.abs(),d);
    while y!=0 { (x,y)=(y,x%y); }
    let canonical=if d==1 { format!("{n}") } else {format!("{n}/{d}")};
    if x!=1||canonical!=s { return Err("Noncanonical voltage ratio".into()); }
    Ok(Ratio(n,d))
}
type BranchTable = BTreeMap<String,Option<(Ratio,Ratio,SinhBranch)>>;

fn backbone(w:Backbone)->Result<(usize,Grid,Vec<Ratio>,BranchTable)> {
    if w.schema_version!="clotho.iv_portable_sinh_backbone.v1" || !(1..=12).contains(&w.feature_count) ||
        !(1..=1024).contains(&w.grid.len()) {
        return Err("Unsupported signed-sinh schema, feature dimension or grid size".into());
    }
    let mut branches=BTreeMap::<String,BTreeSet<Ratio>>::new();let mut order=Vec::new();
    let mut binary=BTreeSet::new();let mut grid=Vec::new();let mut ratios=Vec::new();
    for row in w.grid {
        if !canonical_shape_id(&row.branch) { return Err("Invalid signed-sinh branch".into()); }
        let exact=ratio(&row.voltage)?; let v=exact.volts();
        if !branches.contains_key(&row.branch) {order.push(row.branch.clone());}
        if !branches.entry(row.branch.clone()).or_default().insert(exact) ||
            !binary.insert((row.branch.clone(),v.to_bits())) {
            return Err("Duplicate or binary64-collapsed signed-sinh grid".into());
        }
        grid.push((row.branch,v));ratios.push(exact);
    }
    if order.len()!=w.branches.len() || order.len()>32 {return Err("Backbone branch roster mismatch".into());}
    let mut fits=BranchTable::new();
    for (b,row) in order.into_iter().zip(w.branches) {
        if b!=row.branch {return Err("Backbone branch order differs from grid".into());}
        if let Some(x)=row.fit {
            let lo=ratio(&x.support[0])?;let hi=ratio(&x.support[1])?;
            if !lo.fraction_le(hi)||!branches[&b].contains(&lo)||!branches[&b].contains(&hi) {
                return Err("Backbone support must match two exact knots of its own branch".into());
            }
            let y=SinhBranch{kind:x.kind,beta:x.beta,v0:ratio(&x.v0_volts)?.volts(),
                shape_scale:x.shape_scale,current_scale:x.current_scale,support:(lo.volts(),hi.volts()),
                stats:x.feature_stats.into_iter().map(|v|(v.lo,v.hi,v.scale,v.center)).collect()};
            y.validate(w.feature_count)?;
            fits.insert(b,Some((lo,hi,y)));
        } else { fits.insert(b,None); }
    }
    Ok((w.feature_count,grid,ratios,fits))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| !["--shape","--backbone","--query","--out"].contains(&k.as_str())) {
        return Err("Unknown signed composite I-V option".into());
    }
    let shape=read_shape(Path::new(required(opts,"--shape")?))?;
    let (count,grid,ratios,fits)=backbone(read_json(Path::new(required(opts,"--backbone")?))?)?;
    if shape.feature_count!=count||!same_grid(&shape.grid,&grid) {
        return Err("Shape and backbone artifacts must share identical signed grid and preread feature width".into());
    }
    let queries:Vec<Query>=read_json(Path::new(required(opts,"--query")?))?;
    if !(1..=4096).contains(&queries.len())||queries.len()*grid.len()>150_000 {
        return Err("Signed composite I-V query roster outside budget".into());
    }
    let mut ids=BTreeSet::new();let mut curves=Vec::with_capacity(queries.len());
    for q in queries {
        if !canonical_shape_id(&q.device_id)||!ids.insert(q.device_id.clone())||q.features.len()!=count||
            q.features.iter().any(|x| !x.is_finite()) {
            return Err("Invalid signed composite I-V query identity or preread features".into());
        }
        let (mut baseline_a,mut baseline_status,mut outside)=(Vec::new(),Vec::new(),Vec::new());
        let checks:Result<BTreeMap<_,_>>=fits.iter().map(|(branch,fit)| {
            let x=fit.as_ref().map(|(_,_,model)| model.outside_feature_support(&q.features)).transpose()?;
            Ok((branch,x))
        }).collect();
        let checks=checks?;
        for ((b,v),r) in grid.iter().zip(&ratios) {
            outside.push(checks[b]);
            match &fits[b] {
                None=>{baseline_a.push(None);baseline_status.push("NO_TRAINING_MODEL");}
                Some((lo,hi,model))=>{
                    if !lo.fraction_le(*r)||!r.fraction_le(*hi) {
                        baseline_a.push(None);baseline_status.push("OUTSIDE_TRAINING_VOLTAGE_SUPPORT");
                    } else {
                        let p=model.forecast(*v,&q.features)?;
                        baseline_a.push(p);baseline_status.push(if p.is_some() {"PREDICTED"} else {"UNREPRESENTABLE_PREDICTION"});
                    }
                }
            }
        }
        let current_a=shape.correct(&q.features,&baseline_a)?;
        curves.push(Curve{device_id:q.device_id,baseline_a,current_a,baseline_status,
            preread_outside_marginal_training_range:outside});
    }
    let out=Response{schema_version:"clotho.iv_signed_shape_prediction.v1",grid,curves};
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_canonical_ratio_contract() {
        assert!(ratio("-1/10").unwrap().fraction_le(ratio("0").unwrap()));
        for bad in ["01","-0","2/4","0/2","1/1","1e-2","9007199254740993/10","1/9007199254740993","+1"] {
            assert!(ratio(bad).is_err(),"{bad}");
        }
        assert!(!ratio("9007199254740992/9007199254740991").unwrap().fraction_le(ratio("1").unwrap()));
    }
}
