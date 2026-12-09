//! Preissue a joint raw-standard transfer with only one training pair.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::{
    iv_multiplicity_held_raw_joint::{issue_raw_joint, RawJointForecast},
    iv_square_held_standards_joint::{
        HeldStandardsDesign, ParallelCalibration, ParallelRegistration, ShortRegistration,
        Standard, StandardsStatus,
    },
    iv_square_lead_coupon::LeadCouponBand,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-held-raw-joint-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-held-raw-joint-issued.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    common_fixture_qualified: bool,
    training: Pair,
    design: Design,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Design {
    short: Short,
    second: Parallel,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parallel {
    id: String,
    side: f64,
    copies: u32,
    single_current_a: f64,
    array_total_a: f64,
    qualified: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Short {
    id: String,
    total_current_a: f64,
    qualified: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    registration: Parallel,
    single_terminal_v: [f64; 2],
    array_terminal_v: [f64; 2],
}

impl Parallel {
    fn to_core(&self) -> ParallelRegistration {
        ParallelRegistration {
            id: self.id.clone(),
            side: self.side,
            copies: self.copies,
            single_current_a: self.single_current_a,
            array_total_a: self.array_total_a,
            qualified: self.qualified,
        }
    }
}
impl Short {
    pub(super) fn to_core(&self) -> ShortRegistration {
        ShortRegistration {
            id: self.id.clone(),
            total_current_a: self.total_current_a,
            qualified: self.qualified,
        }
    }
}
impl Pair {
    pub(super) fn to_core(&self) -> ParallelCalibration {
        ParallelCalibration {
            registration: self.registration.to_core(),
            single_terminal_v: self.single_terminal_v,
            array_terminal_v: self.array_terminal_v,
        }
    }
}

pub(super) fn band_json(v: Option<LeadCouponBand>) -> Value {
    match v {
        Some(b) => json!({"lower": b.lower, "upper": b.upper}),
        None => Value::Null,
    }
}

impl Query {
    pub(super) fn build(&self) -> Result<(Vec<u8>, RawJointForecast)> {
        self.plane.check()?;
        if self.schema != QUERY || !valid_id(&self.case_id) {
            return Err("Expected held-raw-joint query schema and valid case ID".into());
        }
        let design = HeldStandardsDesign {
            short: self.design.short.to_core(),
            second: self.design.second.to_core(),
        };
        let p = issue_raw_joint(&self.training.to_core(), &design, self.common_fixture_qualified)?;
        let f = p.standards();
        let status = match f.status {
            StandardsStatus::Issued => "issued",
            StandardsStatus::CalibrationIncompatible => "calibration_incompatible",
            StandardsStatus::Hold => "hold",
        };
        let vertices: Vec<_> = f
            .joint_vertices()
            .iter()
            .enumerate()
            .map(|(i, v)| json!({
                "lead": v.lead, "short_and_second_contrast_v": v.voltages_v,
                "lead_short_and_second_contrast_cf": f.joint_vertex_cf(i)
            }))
            .collect();
        let out = json!({
            "schema": ISSUED, "case_id": self.case_id, "query": self,
            "result": {
                "status": status, "reason": f.reason,
                "short_v": band_json(f.marginal_v(Standard::MetalShort)),
                "second_contrast_v": band_json(f.marginal_v(Standard::SecondSizeContrast)),
                "joint_vertices": vertices,
                "design_rank": p.design_rank(),
                "design_relation_cf": p.design_relation_cf(),
                "design_relation_order": ["training_contrast", "second_contrast", "corrected_short"],
                "design_minors_cf": p.design_minors_cf(),
            },
            "scope": "One fixed qualified common cubic fixture, one raw training-size pair, two withheld standards. The vertex image is joint support, not the rectangle of marginal ranges. Local voltages may differ across the two sizes. IDs and asserted qualifications do not prove current sharing, reference correction, independence, or acquisition order."
        });
        Ok((serde_json::to_vec(&out)?, p))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown held-raw-joint prediction option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&bytes)?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    pub(in crate::iv_held_raw_joint_command) fn registration(id: &str, side: f64, j: f64) -> Value {
        json!({"id":id, "side":side, "copies":2, "single_current_a":j,
            "array_total_a":2.0*j, "qualified":true})
    }
    pub(in crate) fn query() -> Value {
        json!({"schema":QUERY, "case_id":"read-closed", "plane":{"cohort_id":"cohort",
            "plane_id":"plane", "branch_id":"branch", "state_id":"state"},
            "common_fixture_qualified":true,
            "training":{"registration":registration("training",1.0,1.0),
            "single_terminal_v":[8.0,8.0], "array_terminal_v":[12.0,12.0]},
            "design":{"short":{"id":"short", "total_current_a":1.0, "qualified":true},
            "second":registration("held",2.0,0.5)}})
    }
    pub(in crate) struct Temp(pub PathBuf);
    impl Temp {
        pub(in crate) fn new() -> Self {
            let p = std::env::temp_dir().join(format!("clotho-held-raw-{}-{}",
                std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        pub(in crate) fn write(&self, n: &str, v: &Value) {
            fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap();
        }
        pub(in crate) fn read(&self, n: &str) -> Value {
            serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
        }
        pub(in crate) fn opts(&self, args: &[(&str, &str)]) -> HashMap<String,String> {
            args.iter().map(|(k,v)| (String::from(*k),self.0.join(v).to_str().unwrap().to_owned())).collect()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn issue_builds_joint_foil_from_training_only() {
        let t = Temp::new();
        t.write("query", &query());
        run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let issue = t.read("issued");
        assert_eq!(issue["result"]["status"],"issued");
        assert_eq!(issue["result"]["design_rank"],2);
        assert_eq!(issue["result"]["design_relation_cf"],json!([[false,["1"]],[true,["10000"]],[false,["111"]]]));
        assert_eq!(issue["result"]["joint_vertices"].as_array().unwrap().len(),2);
        assert!(issue["query"]["design"]["short"].get("corrected_short_v").is_none());
        let before = fs::read(t.0.join("issued")).unwrap();
        assert!(run(&t.opts(&[("--input","query"),("--out","issued")])).is_err());
        assert_eq!(fs::read(t.0.join("issued")).unwrap(), before);
    }

    #[test]
    fn issue_rejects_labels_and_holds_wrong_current_or_plane_qualification() {
        let t = Temp::new();
        let mut q = query();
        q["design"]["short"]["corrected_short_v"] = json!([3.0,3.0]);
        t.write("query", &q);
        assert!(run(&t.opts(&[("--input","query"),("--out","forbidden")])).is_err());
        assert!(!t.0.join("forbidden").exists());
        let mut q = query();
        q["design"]["second"]["array_total_a"] = json!(1.125);
        t.write("query", &q);
        run(&t.opts(&[("--input","query"),("--out","hold")])).unwrap();
        assert_eq!(t.read("hold")["result"]["status"],"hold");
        assert_eq!(t.read("hold")["result"]["joint_vertices"],json!([]));
        let mut q = query();
        q["plane"]["branch_id"] = json!(" ");
        t.write("query", &q);
        assert!(run(&t.opts(&[("--input","query"),("--out","badplane")])).is_err());
        assert!(!t.0.join("badplane").exists());
    }
}
