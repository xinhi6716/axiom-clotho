//! Freeze measured SHORT apertures before any voltage is read by this command.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::iv_short_clock_moments::{
    issue_clock_short, ClockAtom, ClockModel, ClockShortPlan, ClockWindow,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-short-clock-moments-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-short-clock-moments-issued.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    model: Model,
    pub(super) windows: Vec<Window>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    quadratic_time: bool,
    time_current_interaction: bool,
    common_route_qualified: bool,
    measured_apertures_qualified: bool,
    nuisance_law_qualified: bool,
    metal_nonlinearity_corrected: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Atom {
    pub(super) time: f64,
    pub(super) current_a: f64,
    pub(super) weight: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    pub(super) id: String,
    pub(super) atoms: Vec<Atom>,
    voltage_halfwidth_v: f64,
}

impl Atom {
    pub(super) fn same_as(&self, other: &Self) -> bool {
        self.time.to_bits() == other.time.to_bits()
            && self.current_a.to_bits() == other.current_a.to_bits()
            && self.weight == other.weight
    }
}

impl Query {
    pub(super) fn build(&self) -> Result<(Vec<u8>, ClockShortPlan)> {
        self.plane.check()?;
        if self.schema != QUERY || !valid_id(&self.case_id) {
            return Err("Expected SHORT-clock query schema and valid case ID".into());
        }
        let m = &self.model;
        let model = ClockModel {
            quadratic_time: m.quadratic_time,
            time_current_interaction: m.time_current_interaction,
            common_route_qualified: m.common_route_qualified,
            measured_apertures_qualified: m.measured_apertures_qualified,
            nuisance_law_qualified: m.nuisance_law_qualified,
            metal_nonlinearity_corrected: m.metal_nonlinearity_corrected,
        };
        let windows: Vec<_> = self.windows.iter().map(|w| ClockWindow {
            id: w.id.clone(),
            atoms: w.atoms.iter().map(|a| ClockAtom {
                time: a.time, current_a: a.current_a, weight: a.weight,
            }).collect(),
            voltage_halfwidth_v: w.voltage_halfwidth_v,
        }).collect();
        let p = issue_clock_short(&windows, model)?;
        let mut nuisance = vec!["offset", "mean_time"];
        if model.quadratic_time { nuisance.push("mean_time_squared"); }
        nuisance.push("mean_current");
        if model.time_current_interaction { nuisance.push("mean_time_current"); }
        let out = json!({
            "schema": ISSUED, "case_id": self.case_id, "query": self,
            "result": {
                "status": p.status().as_str(), "rank_nuisance": p.rank_nuisance(),
                "nuisance_order": nuisance,
                "weights_cf": p.weights_cf(), "radius_cf": p.radius_cf(), "radius": p.radius(),
                "alias_cf": p.alias_cf(), "moments_cf": p.moments_cf(),
                "moment_order": ["one", "mean_time", "mean_time_squared", "mean_current",
                    "mean_current_cubed", "mean_time_current"],
            },
            "scope": "Preissued deterministic contrast and hard error radius for one independently qualified corrected metal SHORT route. The exact moments come from supplied attained weighted aperture atoms, not nominal current or clock. IDs and flags cannot prove what the instruments actually acquired or when."
        });
        Ok((serde_json::to_vec(&out)?, p))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown SHORT-clock issue option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&bytes)?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::Value;
    use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize,Ordering}};
    static N: AtomicUsize = AtomicUsize::new(0);

    pub(crate) struct Temp(pub PathBuf);
    impl Temp {
        pub(crate) fn new() -> Self {
            let p = std::env::temp_dir().join(format!("clotho-short-clock-{}-{}",
                std::process::id(), N.fetch_add(1,Ordering::Relaxed)));
            fs::create_dir(&p).unwrap(); Self(p)
        }
        pub(crate) fn write(&self, n: &str, v: &Value) {
            fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap();
        }
        pub(crate) fn read(&self, n: &str) -> Value {
            serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
        }
        pub(crate) fn opts(&self, pairs: &[(&str,&str)]) -> HashMap<String,String> {
            pairs.iter().map(|(k,v)|(String::from(*k),self.0.join(v).to_str().unwrap().to_owned())).collect()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    pub(crate) fn query() -> Value {
        let atom = |t:f64, i:f64| json!({"time":t,"current_a":i,"weight":1});
        let currents = [-1.0,-0.5,0.5,-1.0,1.0];
        let windows: Vec<_> = currents.iter().enumerate().map(|(j,i)| {
            let t = j as f64;
            let atoms = if j == 2 {vec![atom(1.75,0.25),atom(2.25,0.75)]} else {vec![atom(t,*i)]};
            json!({"id":format!("window-{j}"),"atoms":atoms,"voltage_halfwidth_v":1.0/64.0})
        }).collect();
        json!({"schema":QUERY,"case_id":"weights-not-means",
            "plane":{"cohort_id":"reference","plane_id":"sense","branch_id":"transfer","state_id":"frozen"},
            "model":{"quadratic_time":true,"time_current_interaction":false,
                "common_route_qualified":true,"measured_apertures_qualified":true,
                "nuisance_law_qualified":true,"metal_nonlinearity_corrected":true},
            "windows":windows})
    }

    #[test]
    fn preissue_preserves_actual_high_moments_and_guarantee() {
        let t = Temp::new();
        t.write("query",&query());
        let args = t.opts(&[("--input","query"),("--out","issued")]);
        run(&args).unwrap();
        let p = t.read("issued");
        assert_eq!(p["result"]["status"],"issued");
        assert_eq!(p["result"]["rank_nuisance"],4);
        let radius = &p["result"]["radius"];
        let lo = radius[0].as_f64().unwrap();
        let hi = radius[1].as_f64().unwrap();
        assert!(lo <= 127.0/1840.0 && 127.0/1840.0 <= hi);
        let m = &p["result"]["moments_cf"][2];
        let mut ideal = query();
        ideal["windows"][2]["atoms"] = json!([{"time":2.0,"current_a":0.5,"weight":1}]);
        t.write("query",&ideal);
        run(&t.opts(&[("--input","query"),("--out","ideal")])).unwrap();
        let ideal = t.read("ideal");
        let n = &ideal["result"]["moments_cf"][2];
        assert_eq!(m[1],n[1]); assert_eq!(m[3],n[3]);
        assert_ne!(m[2],n[2]); assert_ne!(m[4],n[4]);
        assert!(run(&args).is_err());
        assert_eq!(t.read("issued"),p);
    }

    #[test]
    fn issue_refuses_held_labels_and_holds_uncorrected_metal() {
        let t = Temp::new();
        let mut q = query();
        q["windows"][1]["voltage_v"] = json!([1.0,1.0]);
        t.write("query",&q);
        assert!(run(&t.opts(&[("--input","query"),("--out","bad")])).is_err());
        assert!(!t.0.join("bad").exists());
        let mut q = query();
        q["model"]["metal_nonlinearity_corrected"] = json!(false);
        t.write("query",&q);
        run(&t.opts(&[("--input","query"),("--out","hold")])).unwrap();
        assert_eq!(t.read("hold")["result"]["status"],"metal_cubic_aliased");
        assert!(t.read("hold")["result"]["weights_cf"].is_null());
    }
}
