//! Read-only test of a shared-offset, zero-edge family across two bias knots.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::iv_cross_bias_edge::{project_cross_bias_edge, CrossBiasStatus};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    voltage_v: [f64; 2],
    common_offset_model: bool,
    qualified_regimes: bool,
    readings_a: [[Option<[f64; 2]>; 3]; 2],
}

fn audit(p: Packet) -> Result<Value> {
    if p.schema!="clotho.iv-cross-bias-edge.v1"
        || !p.voltage_v.iter().all(|v|v.is_finite()) || p.voltage_v[0]==p.voltage_v[1] {
        return Err("Unknown cross-bias schema or non-distinct finite voltage coordinates".into());
    }
    if p.readings_a.iter().flatten().flatten().any(|&[l,h]| !l.is_finite()||!h.is_finite()||l>h) {
        return Err("Invalid cross-bias current interval".into());
    }
    let missing:Vec<_>=p.readings_a.iter().flatten().enumerate().filter_map(|(i,r)|r.is_none().then_some(i)).collect();
    let projected=if p.common_offset_model&&p.qualified_regimes{Some(project_cross_bias_edge(p.readings_a)?)}else{None};
    let status=match projected.as_ref().map(|q|&q.status){
        None if !p.common_offset_model=>"hold_model",
        None=>"hold_regime",
        Some(CrossBiasStatus::StrictPositive)=>"strict_positive",
        Some(CrossBiasStatus::StrictNegative)=>"strict_negative",
        Some(CrossBiasStatus::ZeroCompatible)=>"zero_compatible",
        Some(CrossBiasStatus::MissingReadings)=>"missing_readings",
    };
    Ok(json!({
        "schema":"clotho.iv-cross-bias-edge-audit.v1",
        "status":status,"voltage_v":p.voltage_v,"roles":["X1","Y1","Z1","X2","Y2","Z2"],
        "missing_ordinals":missing,
        "determinant_a2":projected.as_ref().and_then(|q|q.determinant_a2),
        "extremizer_masks":projected.and_then(|q|q.extremizer_masks),
        "scope":"Canonical single rectangles X=4×4, Y=2×8, Z=2×6 at two distinct signed voltage points. Attest a shared isotropic edge displacement, compatible state, and common calibrated sensing/regime within each voltage. A common additive per-island leak and positive common gain may each differ between voltages. Strict nonzero excludes shared-offset zero-edge model only; zero may hide proportional edge response. No recovery of edge sign, fresh measurement, or device transfer is implied."
    }))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown cross-bias option".into());}
    let val=audit(read_json(Path::new(required(opts,"--input")?))?)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&val)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet() -> Packet {
        let points=|v: [f64;3]|v.map(|x|Some([x;2]));
        Packet{schema:"clotho.iv-cross-bias-edge.v1".into(),voltage_v:[-0.125,0.25],
            common_offset_model:true,qualified_regimes:true,
            readings_a:[points([25.,27.,21.]),points([44.,46.,36.])]}
    }

    #[test]
    fn status_requires_attested_model_but_never_coerces_equality() {
        let p=packet();
        assert_eq!(audit(p).unwrap()["determinant_a2"],json!([-8.,-8.]));
        let mut p=packet();
        p.common_offset_model=false;
        let q=audit(p).unwrap();
        assert_eq!(q["status"],"hold_model");
        assert!(q["determinant_a2"].is_null());
        let mut p=packet();
        p.readings_a[1][1]=Some([48.;2]);
        assert_eq!(audit(p).unwrap()["status"],"zero_compatible");
        let mut p=packet(); p.voltage_v=[-0.0,0.0];
        assert!(audit(p).is_err());
    }
}
