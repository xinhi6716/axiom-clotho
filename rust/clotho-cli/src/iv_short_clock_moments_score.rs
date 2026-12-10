//! Score delayed hard raw voltage bands for the exact preissued SHORT windows.
use super::{
    create_file, iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,
    iv_short_clock_moments_command::{Atom, Query, ISSUED},
    required, Result,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const OBSERVED: &str = "clotho.iv-short-clock-moments-observed.v1";
const SCORED: &str = "clotho.iv-short-clock-moments-scored.v1";

#[derive(Deserialize)]
struct Frozen {
    schema: String,
    query: Query,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    case_id: String,
    plane: Plane,
    prediction_sha256: String,
    still_qualified: bool,
    windows: Vec<ObservedWindow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedWindow {
    id: String,
    atoms: Vec<Atom>,
    voltage_v: [f64; 2],
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && k != "--prediction") {
        return Err("Unknown SHORT-clock score option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--prediction")?))?;
    let held_bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let f: Frozen = serde_json::from_slice(&raw)?;
    let h: Held = serde_json::from_slice(&held_bytes)?;
    if f.schema != ISSUED || h.schema != OBSERVED
        || h.prediction_sha256 != format!("{:x}", Sha256::digest(&raw))
    {
        return Err("Wrong SHORT-clock schema or issued fingerprint".into());
    }
    if f.query.case_id != h.case_id || f.query.plane != h.plane
        || f.query.windows.len() != h.windows.len()
        || f.query.windows.iter().zip(&h.windows).any(|(q, o)|
            q.id != o.id || q.atoms.len() != o.atoms.len()
                || q.atoms.iter().zip(&o.atoms).any(|(a,b)| !a.same_as(b)))
    {
        return Err("Wrong SHORT-clock case, measure identity or frozen attained aperture sequence".into());
    }
    let (canonical, plan) = f.query.build()?;
    if canonical != raw {
        return Err("Expected original SHORT-clock prediction bytes".into());
    }
    let bands: Vec<_> = h.windows.iter().map(|w| w.voltage_v).collect();
    let r = plan.profile(&bands, h.still_qualified)?;
    let out = json!({
        "schema": SCORED, "case_id": h.case_id, "prediction_sha256": h.prediction_sha256,
        "score": {
            "status": r.status().as_str(), "endpoints_cf": r.endpoints_cf(),
            "endpoints": r.endpoints(), "witnesses_cf": r.witnesses_cf(),
        },
        "scope": "Exact profile over one frozen set of raw SHORT aperture bands. Witness coefficients follow the issued nuisance order, then cubic. This assesses a corrected reference, not an arbitrary device pulse or proof of experimental chronology."
    });
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_clock_moments_command::{self as issue, tests::{query,Temp}};
    use serde_json::Value;
    use std::fs;

    fn start(t: &Temp, q: Value) -> Value {
        t.write("query",&q);
        issue::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let h = format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        let windows: Vec<_> = q["windows"].as_array().unwrap().iter().map(|w| {
            let atoms = w["atoms"].as_array().unwrap();
            let v = atoms.iter().map(|a| {
                let x = a["time"].as_f64().unwrap(); let i = a["current_a"].as_f64().unwrap();
                5.0/16.0*x*x + 1.0/8.0*i*i*i
            }).sum::<f64>() / atoms.len() as f64;
            json!({"id":w["id"],"atoms":w["atoms"],"voltage_v":[v,v]})
        }).collect();
        json!({"schema":OBSERVED,"case_id":q["case_id"],"plane":q["plane"],
            "prediction_sha256":h,"still_qualified":true,"windows":windows})
    }
    fn score(t:&Temp,h:&Value,n:&str)->Result<()> {
        t.write("held",h);
        run(&t.opts(&[("--prediction","issued"),("--input","held"),("--out",n)]))
    }

    #[test]
    fn delayed_actual_apertures_recover_exact_cubic_not_nominal_mean_estimate() {
        let t = Temp::new();
        let h = start(&t,query());
        score(&t,&h,"score").unwrap();
        let r = &t.read("score")["score"];
        assert_eq!(r["status"],"compatible");
        assert_eq!(r["endpoints"],json!([[0.125,0.125],[0.125,0.125]]));
        let mut wide = h.clone();
        wide["windows"][0]["voltage_v"] = json!([-0.25,0.0]);
        score(&t,&wide,"too_wide").unwrap();
        assert_eq!(t.read("too_wide")["score"]["status"],"budget_exceeded");
        let mut hold = h.clone();
        hold["still_qualified"] = json!(false);
        score(&t,&hold,"hold").unwrap();
        assert_eq!(t.read("hold")["score"]["status"],"acquisition_unqualified");
        assert!(t.read("hold")["score"]["endpoints"].is_null());
    }

    #[test]
    fn delayed_score_binds_raw_apertures_and_canonical_issue_bytes() {
        let t = Temp::new();
        let h = start(&t,query());
        let mut swap = h.clone();
        swap["windows"][2]["atoms"].as_array_mut().unwrap().swap(0,1);
        assert!(score(&t,&swap,"swap").is_err());
        let mut replace = h.clone();
        replace["windows"][2]["atoms"] = json!([{"time":2.0,"current_a":0.5,"weight":1}]);
        assert!(score(&t,&replace,"replace").is_err());
        assert!(!t.0.join("replace").exists());
        let mut b = fs::read(t.0.join("issued")).unwrap();
        b.push(b'\n');
        fs::write(t.0.join("issued"),&b).unwrap();
        let mut resign = h;
        resign["prediction_sha256"] = json!(format!("{:x}",Sha256::digest(&b)));
        assert!(score(&t,&resign,"resign").is_err());
        assert!(!t.0.join("resign").exists());
    }
}
