//! Resolve a missing reciprocal mutual with an independently registered open-idle transfer.
use super::{
    create_file, iv_shared_lead_tree_command::valid_roster,
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::iv_reciprocal_idle_transfer::{forecast_with_idle_transfer, IdleRead, IdleStatus};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-reciprocal-idle-query.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    branch_ids: [String;3],
    voltage_v: f64,
    common_qualified_path: bool,
    idle_high_impedance_qualified: bool,
    singles_s: [f64;3],
    pairs_s: [Option<f64>;3],
    read: Read,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Read {
    SingleCurrent { drive: usize, sense: usize, sense_v: f64, drive_a: f64 },
    TiedVoltage { mask: u8, sense: usize, sense_v: f64, drive_v: f64 },
}

fn issue(q: Query) -> Result<Value> {
    if q.schema != QUERY || !valid_roster(&q.branch_ids,q.voltage_v)
        || q.pairs_s.iter().flatten().count()!=2
        || q.singles_s.iter().chain(q.pairs_s.iter().flatten()).any(|v| !v.is_finite() || *v<=0.)
    {
        return Err("Invalid idle transfer schema, branch order, bias, or positive reading count".into());
    }
    let read = match q.read {
        Read::SingleCurrent {drive,sense,sense_v,drive_a}
            if drive<3 && sense<3 && drive!=sense && sense_v.is_finite() && drive_a.is_finite() && drive_a!=0.
            && drive_a.is_sign_positive()==q.voltage_v.is_sign_positive() =>
            IdleRead::SingleCurrent {drive,sense,sense_v,drive_a},
        Read::TiedVoltage {mask,sense,sense_v,drive_v}
            if sense<3 && mask<8 && (1..=2).contains(&mask.count_ones()) && mask & (1<<sense)==0
            && sense_v.is_finite() && drive_v.to_bits()==q.voltage_v.to_bits() =>
            IdleRead::TiedVoltage {mask,sense,sense_v,drive_v},
        _ => return Err("Idle transfer requires an unselected named sense port and a finite drive matching the declared bias polarity (and voltage when supplied)".into()),
    };
    let mut out = json!({"schema":"clotho.iv-reciprocal-idle-forecast.v1",
        "branch_ids":q.branch_ids,"voltage_v":q.voltage_v,"status":"hold_path",
        "missing_pair_index":q.pairs_s.iter().position(Option::is_none),"mutual_ohm":null,
        "missing_pair_s":null,"triple_s":null,
        "scope":"One additional independent transfer observable, not a same-five-input result. Sense must be electrically open and state, sense face and common terminal reference must be qualified. Not instrument control or inferred wiring."});
    if q.common_qualified_path && q.idle_high_impedance_qualified {
        let f = forecast_with_idle_transfer(q.singles_s,q.pairs_s,read)?;
        out["status"] = json!(match f.status {
            IdleStatus::Projected => "projected",
            IdleStatus::IncompatiblePair => "incompatible_pair",
            IdleStatus::NonRationalMutual => "hold_nonrational_mutual",
            IdleStatus::NotPositiveDefinite => "not_positive_definite",
            IdleStatus::NonPassiveAdmittance => "nonpassive_admittance",
            IdleStatus::IncompatibleIdle => "incompatible_idle",
            IdleStatus::UninformativeIdle => "hold_uninformative_idle",
        });
        out["missing_pair_index"] = json!(f.missing_pair_index);
        out["mutual_ohm"] = json!(f.mutual_ohm);
        out["missing_pair_s"] = json!(f.missing_pair_s);
        out["triple_s"] = json!(f.triple_s);
    }
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|x| x!="--input" && x!="--out") {
        return Err("Unknown idle transfer option".into());
    }
    let q = read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&issue(q)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_five_packets_separate_only_with_qualified_open_idle_measurement() {
        let q = |sense_v:f64, qualified: bool| Query {
            schema:QUERY.into(),branch_ids:["A".into(),"B".into(),"C".into()],
            voltage_v:1., common_qualified_path:true, idle_high_impedance_qualified:qualified,
            singles_s:[85.;3],pairs_s:[Some(136.),Some(136.),None],
            read:Read::SingleCurrent{drive:1,sense:2,sense_v,drive_a:85.}
        };
        assert_eq!(issue(q(1./16., true)).unwrap()["triple_s"],json!([187.,187.]));
        assert_eq!(issue(q(1./4., true)).unwrap()["triple_s"],json!([170.,170.]));
        assert_eq!(issue(q(1./4., false)).unwrap()["status"],"hold_path");
        let mut wrong = q(1./16., true);
        wrong.read = Read::TiedVoltage{mask:3,sense:2,sense_v:0.5,drive_v:2.};
        assert!(issue(wrong).is_err());
        let mut wrong = q(1./16., true);
        wrong.voltage_v = -1.;
        assert!(issue(wrong).is_err());
    }
}
