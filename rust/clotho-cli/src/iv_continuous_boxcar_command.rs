//! Native design and subsequent exact conditioning for a continuous-time
//! uniform mean with qualified pins and noiseless interior point reports.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_continuous_boxcar::{
    plan_continuous_boxcar, plan_continuous_boxcar_rational, BoxcarPlan, BoxcarSection,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-continuous-boxcar-query.v1";
const DESIGN: &str = "clotho.iv-continuous-boxcar-design.v1";
const OBS: &str = "clotho.iv-continuous-boxcar-observations.v1";
const CONDITIONAL: &str = "clotho.iv-continuous-boxcar-conditioned.v1";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Fields<N> {
    schema: String,
    endpoints_time_s: [N; 2],
    endpoints_value_v: [N; 2],
    max_rate_v_per_s: Option<N>,
    exact_cut_times_s: Vec<N>,
    assumptions_qualified: bool,
}

// Whole query shares one numeric encoding. Mixing a rounded binary tick and
// an exact rational time within one artifact is deliberately not implicit.
#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum Query {
    Binary(Fields<f64>),
    Ratio(Fields<[i64; 2]>),
}

impl Query {
    fn build(&self) -> Result<(Vec<u8>,BoxcarPlan)> {
        let schema = match self { Self::Binary(q) => &q.schema, Self::Ratio(q) => &q.schema };
        if schema != QUERY { return Err("Unknown continuous boxcar query schema".into()); }
        let p = match self {
            Self::Binary(q) => plan_continuous_boxcar(q.endpoints_time_s, q.endpoints_value_v,
                q.max_rate_v_per_s, &q.exact_cut_times_s, q.assumptions_qualified),
            Self::Ratio(q) => plan_continuous_boxcar_rational(q.endpoints_time_s, q.endpoints_value_v,
                q.max_rate_v_per_s, &q.exact_cut_times_s, q.assumptions_qualified),
        }?;
        let out=json!({"schema":DESIGN,"query":self,"status":p.status(),
            "worst_width_cf":p.worst_width_cf(),"prior_mean_range_cf":p.prior_mean_range_cf(),
            "attained_means_cf":p.attained_means_cf(),"witness_paths_cf":p.witness_paths_cf(),
            "common_reports_cf":p.common_reports_cf(),
            "scope":"Uniform continuous-time mean between two already known pins, hard Lipschitz rate, noiseless preset interior point reports. Width is worst over possible values, not a physical forecast before the endpoint. Returned report values and piecewise-linear paths are extremizing witnesses, not observations."});
        Ok((serde_json::to_vec(&out)?,p))
    }
}

#[derive(Deserialize)]
struct Frozen {query:Query}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observations<N> {schema:String, plan_sha256:String, reports:Vec<[N;2]>}

fn check_binding(schema:&str, claimed:&str, sha:&str)->Result<()> {
    if schema!=OBS || claimed!=sha {
        Err("Observations must bind the exact canonical continuous-boxcar design".into())
    } else {Ok(())}
}

fn condition(frozen:&[u8],payload:&[u8])->Result<Vec<u8>> {
    let f:Frozen=serde_json::from_slice(frozen)?;
    let (original,p)=f.query.build()?;
    if original!=frozen {return Err("Altered or noncanonical continuous boxcar design".into());}
    let sha=format!("{:x}",Sha256::digest(frozen));
    let section:BoxcarSection=match f.query {
        Query::Binary(_) => {
            let r:Observations<f64>=serde_json::from_slice(payload)?;
            check_binding(&r.schema,&r.plan_sha256,&sha)?;
            p.section(&r.reports)?
        }
        Query::Ratio(_) => {
            let r:Observations<[i64;2]>=serde_json::from_slice(payload)?;
            check_binding(&r.schema,&r.plan_sha256,&sha)?;
            p.section_rational(&r.reports)?
        }
    };
    let out=json!({"schema":CONDITIONAL,"plan_sha256":sha,"status":section.status(),
        "mean_range_cf":section.mean_range_cf(),"witness_paths_cf":section.witness_paths_cf(),
        "scope":"Conditional continuous-time mean range. Paths attain the endpoints under the exact registered point values; this is not evidence of hardware timing or an instrument aperture response."});
    Ok(serde_json::to_vec(&out)?)
}

pub(super) fn run(cmd:&str,opts:&HashMap<String,String>)->Result<()> {
    let conditioned=match cmd {
        "design-iv-continuous-boxcar"=>false,
        "condition-iv-continuous-boxcar"=>true,
        _=>return Err("Unknown continuous boxcar operation".into()),
    };
    if opts.keys().any(|k|k!="--input" && k!="--out" && !(conditioned && k=="--prediction")) {
        return Err("Unexpected continuous boxcar option".into());
    }
    let input=read_frozen(Path::new(required(opts,"--input")?))?;
    let bytes=if conditioned {
        condition(&read_frozen(Path::new(required(opts,"--prediction")?))?,&input)?
    } else {serde_json::from_slice::<Query>(&input)?.build()?.0};
    create_file(Path::new(required(opts,"--out")?),&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;

    fn query()->Value {json!({"schema":QUERY,"endpoints_time_s":[0,3],"endpoints_value_v":[0,1.5],
        "max_rate_v_per_s":1,"exact_cut_times_s":[1,2],"assumptions_qualified":true})}
    fn obs(b:&[u8],reports:Value)->Value {json!({"schema":OBS,"plan_sha256":format!("{:x}",Sha256::digest(b)),"reports":reports})}
    fn fraction(q:&mut Value) {
        q["endpoints_time_s"]=json!([[0,1],[1,1]]);q["endpoints_value_v"]=json!([[0,1],[1,2]]);
        q["max_rate_v_per_s"]=json!([1,1]);q["exact_cut_times_s"]=json!([[1,3],[2,3]]);
    }
    #[test]
    fn real_file_workflow_uses_canonical_pre_report_plan_and_preserves_it() {
        let tmp=Temp::new();let mut q=query();tmp.write("q",&q);
        run("design-iv-continuous-boxcar",&tmp.opts(&[("--input","q"),("--out","plan")])).unwrap();
        let plan=std::fs::read(tmp.0.join("plan")).unwrap();
        let p:Value=serde_json::from_slice(&plan).unwrap();
        assert_eq!(p["status"],"issued");assert_eq!(p["schema"],DESIGN);
        let o=obs(&plan,json!([[1,0],[2,0.5]]));tmp.write("r",&o);
        run("condition-iv-continuous-boxcar",&tmp.opts(&[("--prediction","plan"),("--input","r"),("--out","s")])).unwrap();
        let s=tmp.read("s");assert_eq!(s["status"],"conditioned");
        assert_ne!(p["attained_means_cf"],s["mean_range_cf"]);
        assert_eq!(std::fs::read(tmp.0.join("plan")).unwrap(),plan);
        let s:Value=serde_json::from_slice(&condition(&plan,&serde_json::to_vec(&obs(&plan,json!([[2,0.5]]))).unwrap()).unwrap()).unwrap();
        assert_eq!(s["status"],"missing_registered_point_reports");assert!(s["mean_range_cf"].is_null());
        q["reports"]=json!([[1,0]]);tmp.write("leak",&q);
        assert!(run("design-iv-continuous-boxcar",&tmp.opts(&[("--input","leak"),("--out","no")])).is_err());
        assert!(!tmp.0.join("no").exists());
    }
    #[test]
    fn non_dyadic_wire_exactness_wrong_membership_wrong_binding_and_rehashed_edits() {
        let mut q=query();fraction(&mut q);
        let (p,model)=serde_json::from_value::<Query>(q.clone()).unwrap().build().unwrap();
        assert_eq!(model.worst_width_cf().unwrap(),(false,vec!["0".into(),"1000".into()]));
        let json_out=|r| -> Value {
            serde_json::from_slice(&condition(&p,&serde_json::to_vec(&obs(&p,r)).unwrap()).unwrap()).unwrap()
        };
        assert_eq!(json_out(json!([[[1,3],[0,1]],[[2,3],[1,6]]]))["status"],"conditioned");
        assert_eq!(json_out(json!([[[1,3],[2,1]],[[2,3],[1,6]]]))["status"],"incompatible_point_reports");
        assert!(condition(&p,&serde_json::to_vec(&obs(&p,json!([[0.3333,0]]))).unwrap()).is_err());
        assert!(condition(&p,&serde_json::to_vec(&obs(&p,json!([[[1,4],[0,1]]]))).unwrap()).is_err());
        let altered={let mut json:Value=serde_json::from_slice(&p).unwrap();json["worst_width_cf"]=Value::Null;serde_json::to_vec(&json).unwrap()};
        assert!(condition(&altered,&serde_json::to_vec(&obs(&altered,json!([]))).unwrap()).is_err());
        let mut o=obs(&p,json!([]));o["plan_sha256"]=json!("other");assert!(condition(&p,&serde_json::to_vec(&o).unwrap()).is_err());
        q["exact_cut_times_s"]=json!([0.25]);assert!(serde_json::from_value::<Query>(q).is_err());
    }
}
