//! Label-free passive reciprocal forecasts over five masks or a shared exact quadratic field.
use super::{
    create_file, iv_shared_lead_tree_command::valid_roster,
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::iv_reciprocal_algebraic_port::{
    forecast_reciprocal_algebraic_three_port, AlgebraicReciprocalForecast, AlgebraicReciprocalStatus,
};
use clotho_core::iv_reciprocal_five_port::{
    forecast_reciprocal_five_port, FivePortForecast, FivePortStatus, FivePortSupport,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const FIVE: &str = "clotho.iv-reciprocal-five-port-query.v1";
const SIX: &str = "clotho.iv-reciprocal-algebraic-port-query.v1";
pub(super) const FIVE_ISSUED: &str = "clotho.iv-reciprocal-five-port-issued.v1";
pub(super) const SIX_ISSUED: &str = "clotho.iv-reciprocal-algebraic-port-issued.v1";
const SCOPE: &str = "One stable signed terminal bias, exact positive conductance points, and unchanged reciprocal grounded passive response. Unselected ports are open, not clamped. Point inputs are exact decimal-to-binary readings, not uncertainty brackets. The model is locally linear at the declared condition; neither actual circuit wiring nor new-device accuracy is identified.";

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) branch_ids: [String; 3],
    pub(super) voltage_v: f64,
    pub(super) common_qualified_path: bool,
    singles_s: [f64; 3],
    pairs_s: [Option<f64>; 3],
}

impl Query {
    fn five(&self) -> Result<bool> {
        match self.schema.as_str() {
            FIVE => Ok(true),
            SIX => Ok(false),
            _ => Err("Unknown reciprocal forecast schema".into()),
        }
    }

    pub(super) fn omitted_pair(&self) -> Option<usize> {
        self.pairs_s.iter().position(Option::is_none)
    }

    pub(super) fn five_forecast(&self) -> Result<Option<FivePortForecast>> {
        if !self.five()? {
            return Err("Expected a five-mask reciprocal forecast".into());
        }
        if self.common_qualified_path {
            Ok(Some(forecast_reciprocal_five_port(self.singles_s, self.pairs_s)?))
        } else {
            Ok(None)
        }
    }
    pub(super) fn six_forecast(&self) -> Result<Option<AlgebraicReciprocalForecast>> {
        if self.five()? {
            return Err("Expected a six-mask algebraic reciprocal forecast".into());
        }
        if !self.common_qualified_path {
            return Ok(None);
        }
        let [Some(ab),Some(ac),Some(bc)] = self.pairs_s else {
            return Err("Six-mask reciprocal forecast requires all three pair points".into());
        };
        Ok(Some(forecast_reciprocal_algebraic_three_port(self.singles_s,[ab,ac,bc])?))
    }

}

fn render_support(x: FivePortSupport) -> Value {
    json!({
        "lower": x.lower, "upper": x.upper,
        "lower_attained": x.lower_attained, "upper_attained": x.upper_attained,
    })
}

pub(super) fn issue(q: &Query) -> Result<Value> {
    let five = q.five()?;
    if !valid_roster(&q.branch_ids, q.voltage_v)
        || q.singles_s.iter().chain(q.pairs_s.iter().flatten()).any(|x| !x.is_finite() || *x <= 0.)
        || q.pairs_s.iter().flatten().count() != if five {2} else {3}
    {
        return Err("Invalid reciprocal roster, positive readings, or number of masks".into());
    }
    let mut out = json!({"schema":if five {FIVE_ISSUED} else {SIX_ISSUED},"query":q,
        "branch_ids":q.branch_ids,"voltage_v":q.voltage_v,"scope":SCOPE,
        "status":"hold_path","triple_s":null,"mutual_ohm":null});
    if five {
        out["missing_pair"] = json!(q.pairs_s.iter().position(Option::is_none));
        if let Some(f) = q.five_forecast()? {
            out["status"] = json!(match f.status {
                FivePortStatus::Projected => "projected",
                FivePortStatus::IncompatiblePair => "incompatible_pair",
                FivePortStatus::NotPositiveDefinite => "not_positive_definite",
                FivePortStatus::NonRationalMutual => "hold_nonrational_mutual",
                FivePortStatus::NoPassiveCompletion => "no_passive_completion",
            });
            out["triple_s"] = json!(f.triple_s.map(render_support));
            out["mutual_ohm"] = json!(f.mutual_ohm.map(render_support));
        }
    } else {
        out["effective_tree_compatible"] = Value::Null;
        out["mutual_minimum_repeated"] = Value::Null;
        if let Some(f) = q.six_forecast()? {
            out["status"] = json!(match f.status {
                AlgebraicReciprocalStatus::Projected => "projected",
                AlgebraicReciprocalStatus::IncompatiblePair => "incompatible_pair",
                AlgebraicReciprocalStatus::UnrelatedMutualFields => "hold_unrelated_mutual_fields",
                AlgebraicReciprocalStatus::NotPositiveDefinite => "not_positive_definite",
                AlgebraicReciprocalStatus::NonPassiveAdmittance => "nonpassive_admittance",
            });
            out["triple_s"] = json!(f.triple_s);
            out["mutual_ohm"] = json!(f.mutual_ohm);
            out["effective_tree_compatible"] = json!(f.effective_tree_compatible);
            out["mutual_minimum_repeated"] = json!(f.mutual_minimum_repeated);
        }
    }
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>, five: bool) -> Result<()> {
    if opts.keys().any(|x| x != "--input" && x != "--out") {
        return Err("Unknown reciprocal forecast option".into());
    }
    let q: Query = read_json(Path::new(required(opts,"--input")?))?;
    if q.five()? != five {
        return Err("Reciprocal command and input schema disagree".into());
    }
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&issue(&q)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(schema: &str, pairs_s: [Option<f64>;3], path: bool) -> Query {
        serde_json::from_value(json!({"schema":schema,"branch_ids":["A","B","C"],
            "voltage_v":0.125,"common_qualified_path":path,"singles_s":[5,5,5],
            "pairs_s":pairs_s})).unwrap()
    }

    #[test]
    fn five_reports_distinct_attainment_and_qualified_omission() {
        let f = issue(&q(FIVE, [Some(8.),Some(8.),None], true)).unwrap();
        assert_eq!(f["missing_pair"],2);
        assert_eq!(f["triple_s"],json!({"lower":[8.,8.],"upper":[11.,11.],
            "lower_attained":false,"upper_attained":true}));
        assert_eq!(issue(&q(FIVE,[None,Some(8.),Some(8.)],false)).unwrap()["status"],"hold_path");
        assert!(issue(&q(FIVE,[None,None,Some(8.)],false)).is_err());
        assert!(issue(&q(SIX,[Some(8.),Some(8.),None],true)).is_err());
    }
}
