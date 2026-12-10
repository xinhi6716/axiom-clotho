use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_reference_gain_contrast::{contrast, Standard};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_bands_qualified: bool,
    device_difference: Option<Value>,
    reference_difference: Option<Value>,
    gain_prior: Option<Value>,
    nominal_gain: Option<Value>,
    standards: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputStandard {
    stimulus: [f64; 2],
    response: [f64; 2],
}

fn decode<T: DeserializeOwned>(v: Option<Value>) -> Result<T> {
    Ok(serde_json::from_value(
        v.ok_or("missing qualified payload")?,
    )?)
}

fn evaluate(bytes: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(bytes)?;
    if q.schema != "clotho.iv-reference-gain-contrast-query.v1" {
        return Err("unsupported reference gain query schema".into());
    }
    let schema = "clotho.iv-reference-gain-contrast-result.v1";
    let hold = |reason| json!({"schema":schema,"status":"hold","reason":reason,"gain_cf":null,"corrected_cf":null,"nominal_cf":null,"direction":null,"nominal_direction":null,"nominal_gain_supported":null});
    if !q.same_transfer_qualified || !q.joint_hard_bands_qualified {
        return Ok(hold("unqualified_reference_transfer_or_bands"));
    }
    if [
        &q.device_difference,
        &q.reference_difference,
        &q.gain_prior,
        &q.nominal_gain,
        &q.standards,
    ]
    .into_iter()
    .any(Option::is_none)
    {
        return Ok(hold("missing_qualified_packet"));
    }
    let s: Vec<InputStandard> = decode(q.standards)?;
    let standards: Vec<_> = s
        .into_iter()
        .map(|s| Standard {
            stimulus: s.stimulus,
            response: s.response,
        })
        .collect();
    let Some(x)=contrast(decode(q.device_difference)?,decode(q.reference_difference)?,decode(q.gain_prior)?,decode(q.nominal_gain)?,&standards)? else {
       return Ok(hold("incompatible_common_gain"));
    };
    Ok(
        json!({"schema":schema,"status":"issued","reason":null,"gain_cf":x.gain_cf,"corrected_cf":x.corrected_cf,"nominal_cf":x.nominal_cf,"direction":x.direction,"nominal_direction":x.nominal_direction,"nominal_gain_supported":x.nominal_gain_supported}),
    )
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown reference gain option".into());
    }
    let data = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = evaluate(&data)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
