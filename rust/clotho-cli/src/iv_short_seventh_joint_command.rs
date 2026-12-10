//! Issue a genuinely withheld seventh SHORT and second-size forecast.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::iv_short_clock_moments::{
    seventh_joint::{issue_seventh_joint, CellAtom, SeventhForecast, SeventhRawPair, ShortBand, SizeLaw},
    ClockAtom, ClockModel, ClockWindow,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-short-seventh-joint-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-short-seventh-joint-issued.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    model: Model,
    training_pair: RawPair,
    references: Vec<Reference>,
    pub(super) held_size: Size,
    pub(super) held_short: Window,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Model {
    quadratic_time: bool,
    time_current_interaction: bool,
    common_route_qualified: bool,
    measured_apertures_qualified: bool,
    nuisance_law_qualified: bool,
    metal_nonlinearity_corrected: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    id: String,
    atoms: Vec<TimeAtom>,
    voltage_halfwidth_v: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimeAtom {
    time: f64,
    current_a: f64,
    weight: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Size {
    id: String,
    side: f64,
    copies: u32,
    atoms: Vec<CurrentAtom>,
    qualified: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CurrentAtom {
    current_a: f64,
    weight: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawPair {
    registration: Size,
    single_terminal_v: [f64;2],
    array_terminal_v: [f64;2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    window: Window,
    voltage_v: [f64;2],
}

impl Size {
    pub(super) fn id(&self) -> &str { &self.id }
    pub(super) fn to_core(&self) -> SizeLaw {
        SizeLaw { id:self.id.clone(), side:self.side, copies:self.copies,
            atoms:self.atoms.iter().map(|a| CellAtom{current_a:a.current_a, weight:a.weight}).collect(),
            qualified:self.qualified }
    }
    pub(super) fn same_as(&self, b:&Self) -> bool {
        self.id==b.id && self.side.to_bits()==b.side.to_bits() && self.copies==b.copies
            && self.qualified==b.qualified && self.atoms.len()==b.atoms.len()
            && self.atoms.iter().zip(&b.atoms).all(|(a,b)|
                a.current_a.to_bits()==b.current_a.to_bits() && a.weight==b.weight)
    }
}

impl Window {
    pub(super) fn id(&self) -> &str { &self.id }
    pub(super) fn to_core(&self) -> ClockWindow {
        ClockWindow { id:self.id.clone(), voltage_halfwidth_v:self.voltage_halfwidth_v,
            atoms:self.atoms.iter().map(|a|
                ClockAtom{time:a.time,current_a:a.current_a,weight:a.weight}).collect() }
    }
    pub(super) fn support_times(&self) -> Option<[f64;2]> {
        let first=self.atoms.first()?.time;
        if self.atoms.iter().any(|a| !a.time.is_finite()) {return None;}
        Some(self.atoms.iter().fold([first,first],|[lo,hi],a|[lo.min(a.time),hi.max(a.time)]))
    }
    pub(super) fn same_as(&self, b:&Self) -> bool {
        self.id==b.id && self.voltage_halfwidth_v.to_bits()==b.voltage_halfwidth_v.to_bits()
            && self.atoms.len()==b.atoms.len() && self.atoms.iter().zip(&b.atoms).all(|(a,b)|
                a.time.to_bits()==b.time.to_bits() && a.current_a.to_bits()==b.current_a.to_bits()
                    && a.weight==b.weight)
    }
}

impl Model {
    pub(super) fn to_core(&self) -> ClockModel {
        ClockModel {
            quadratic_time:self.quadratic_time,
            time_current_interaction:self.time_current_interaction,
            common_route_qualified:self.common_route_qualified,
            measured_apertures_qualified:self.measured_apertures_qualified,
            nuisance_law_qualified:self.nuisance_law_qualified,
            metal_nonlinearity_corrected:self.metal_nonlinearity_corrected,
        }
    }
}

impl RawPair {
    pub(super) fn id(&self) -> &str { self.registration.id() }
    pub(super) fn to_core(&self) -> SeventhRawPair {
        SeventhRawPair {
            registration:self.registration.to_core(),
            single_terminal_v:self.single_terminal_v,array_terminal_v:self.array_terminal_v,
        }
    }
}

impl Query {
    pub(super) fn build(&self) -> Result<(Vec<u8>,SeventhForecast)> {
        self.plane.check()?;
        if self.schema!=QUERY || !valid_id(&self.case_id) {
            return Err("Expected withheld-SHORT joint query schema and valid case ID".into());
        }
        let train=self.training_pair.to_core();
        let train_refs:Vec<_>=self.references.iter().map(|r| ShortBand{
            window:r.window.to_core(),voltage_v:r.voltage_v}).collect();
        let model=self.model.to_core();
        let p=issue_seventh_joint(&train,&train_refs,&self.held_size.to_core(),
            &self.held_short.to_core(),model)?;
        let out=json!({
            "schema":ISSUED,"case_id":self.case_id,"query":self,
            "result":{"status":p.status(),"vertices":p.vertices(),"vertices_cf":p.vertices_cf(),
                "marginals_cf":p.marginals_cf(),
                "coordinate_order":["seventh_raw_short_v","second_size_array_minus_single_v"]},
            "scope":"Six attained metal SHORT reference windows and the first-size pair are training inputs. Only registered operators, geometry and qualifications specify the withheld seventh SHORT and second size. Vertex hull (including a point or segment) is simultaneous support, not independent ranges. Qualification and chronology are external facts."
        });
        Ok((serde_json::to_vec(&out)?,p))
    }
}

pub(super) fn run(opts:&HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out") {
        return Err("Unknown withheld-SHORT joint issue option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--input")?))?;
    let q:Query=serde_json::from_slice(&bytes)?;
    let (out,_)=q.build()?;
    create_file(Path::new(required(opts,"--out")?),&out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::Value;
    use std::{fs,path::PathBuf,sync::atomic::{AtomicUsize,Ordering}};
    static N:AtomicUsize=AtomicUsize::new(0);
    pub(crate) struct Temp(pub PathBuf);
    impl Temp {
        pub(crate) fn new()->Self {
            let p=std::env::temp_dir().join(format!("clotho-short-seventh-{}-{}",std::process::id(),
                N.fetch_add(1,Ordering::Relaxed)));
            fs::create_dir(&p).unwrap();Self(p)
        }
        pub(crate) fn write(&self,n:&str,v:&Value) {
            fs::write(self.0.join(n),serde_json::to_vec(v).unwrap()).unwrap();
        }
        pub(crate) fn read(&self,n:&str)->Value {
            serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
        }
        pub(crate) fn opts(&self,pairs:&[(&str,&str)])->HashMap<String,String>{
            pairs.iter().map(|(k,v)|(String::from(*k),self.0.join(v).to_str().unwrap().to_owned())).collect()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}
    }
    pub(crate) fn query()->Value{
        let window=|id:&str,t:f64,i:f64,b:f64|json!({"id":id,"atoms":[
            {"time":t,"current_a":i,"weight":1}],"voltage_halfwidth_v":b});
        let size=|id:&str,side:f64,i:f64|json!({"id":id,"side":side,"copies":2,"qualified":true,
            "atoms":[{"current_a":i,"weight":1}]});
        let refs:Vec<_>=[-1.0,-0.5,0.5,-1.0,1.0,0.25].into_iter().enumerate().map(|(i,x)|{
            let voltage=0.5*x+0.25*x*x*x;
            let e=if i==5{365.0/8192.0}else{0.0};
            json!({"window":window(&format!("reference-{i}"),i as f64,x,e),
                "voltage_v":[voltage-e,voltage+e]})
        }).collect();
        json!({"schema":QUERY,"case_id":"same-reference-world",
            "plane":{"cohort_id":"synthetic","plane_id":"sense","branch_id":"branch","state_id":"state"},
            "model":{"quadratic_time":true,"time_current_interaction":true,
                "common_route_qualified":true,"measured_apertures_qualified":true,
                "nuisance_law_qualified":true,"metal_nonlinearity_corrected":true},
            "training_pair":{"registration":size("first",1.0,1.0),
                "single_terminal_v":[8.0,8.0],"array_terminal_v":[12.0,12.0]},
            "references":refs,"held_size":size("second",2.0,0.5),"held_short":window("future",6.0,0.5,0.125)})
    }
    #[test]
    fn issue_reports_two_attained_endpoints_not_four_box_corners() {
        let t=Temp::new();t.write("query",&query());
        let opts=t.opts(&[("--input","query"),("--out","issued")]);
        run(&opts).unwrap();
        let o=t.read("issued");
        assert_eq!(o["result"]["status"],"issued");
        assert_eq!(o["result"]["vertices_cf"].as_array().unwrap().len(),2);
        assert!(o["query"]["held_short"].get("voltage_v").is_none());
        assert!(run(&opts).is_err());
        assert_eq!(t.read("issued"),o);
    }
    #[test]
    fn issue_rejects_held_read_in_label_free_registration(){
        let t=Temp::new();let mut q=query();
        q["held_size"]["array_terminal_v"]=json!([9.0,9.0]);
        t.write("query",&q);
        assert!(run(&t.opts(&[("--input","query"),("--out","bad")])).is_err());
        assert!(!t.0.join("bad").exists());
    }
}
