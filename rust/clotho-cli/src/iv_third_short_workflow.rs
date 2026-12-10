//! Three-stage, label-separated SHORT workflow. A digest binds supplied bytes;
//! an external dated record is still needed to establish real-world chronology.
//!
//! Protocol (fresh output file each time):
//! 1. `freeze-iv-third-short-bank --input query.json --out bank.json` freezes
//!    the complete ordered roster, measured atom contracts, signed error bounds
//!    and the known first active pair. No reference, mixed, or third raw label.
//! 2. `issue-iv-third-short-window --prediction bank.json --input prior.json --out issued.json`
//!    takes the bank SHA-256, observed fixed references and first two mixed
//!    reports, and optionally already admitted second-size evidence. Every read
//!    must have the registered identity and ordered attained operator. Exact
//!    minima/maxima are reported for *each original island*, never their hull.
//! 3. `score-iv-third-short-window --prediction issued.json --input observed.json --out scored.json`
//!    takes the issued SHA-256 and ONLY the selected read; if none was selected,
//!    send a null measurement. A score preserves all surviving k pieces and
//!    complete original-raw witnesses. A null list is a hold, not an empty set.
//!
//! Alternative commands freeze/issue/score-iv-third-short-minimax use their
//! own bank, prior and observation schemas. They minimize the worst remaining
//! diameter of k for a qualified fixed affine read and can therefore select
//! on a single island. Choose that wire at freeze, not after reading priors.
//!
//! Each input has a versioned schema and the same case / clock / physical
//! plane identity. Example complete packets are assembled in the sibling tests.
//! Both parent artifacts are canonical, fresh-create JSON. Save the original
//! bytes for the next stage; a semantically identical reserialization need not
//! bind. Exact rationals are [negative, unsigned binary continued-fraction
//! terms]; irrational roots specify monic x²+linear*x+constant and root order.
use super::{create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_multiplicity_aperture_moments::ApertureAtom;
use clotho_core::iv_short_clock_moments::{ClockAtom, ClockModel, mixture_aperture::{
    FirstPair, MixtureDesign, MixturePlanStatus, MixtureQualification, RawBand,
    ReferenceWindow, SecondBands, SizeLaw, shared_mixture::{
        issue_shared, AdditionalWindow, AlgebraicValue, ExactAlgebraic, MixedErrorOffsets,
        ReportedMixedShort, SharedHardBandPlan, SharedStatus, third_window::{IssuedThird, ThirdBank, ThirdCandidate},
    }}};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::{BTreeSet, HashMap}, path::Path};

#[path="iv_third_short_score.rs"]
mod score;
#[path="iv_third_short_minimax_command.rs"]
mod minimax;

const QUERY: &str = "clotho.iv-third-short-query.v1";
const FROZEN: &str = "clotho.iv-third-short-bank.v1";
const PRIOR: &str = "clotho.iv-third-short-prior.v1";
const ISSUED: &str = "clotho.iv-third-short-issued.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity { case_id: String, plane: Plane, clock_id: String }
impl Identity {
    fn verify(&self) -> Result<()> {
        self.plane.check()?;
        if !valid_id(&self.case_id) || !valid_id(&self.clock_id) {
            return Err("Invalid SHORT case or clock ID".into());
        }
        Ok(())
    }
    fn matches(&self, other: &Self) -> bool {
        self.case_id == other.case_id && self.clock_id == other.clock_id && self.plane == other.plane
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Atom { time: f64, current_a: f64, weight: u32 }
impl Atom {
    fn to_core(&self) -> ClockAtom {
        ClockAtom { time: self.time, current_a: self.current_a, weight: self.weight }
    }
}
type Operators = [Vec<Atom>; 2];
fn to_ops(a: &Operators) -> [Vec<ClockAtom>; 2] {
    std::array::from_fn(|i| a[i].iter().map(Atom::to_core).collect())
}
fn same_atoms(a: &[Atom], b: &[Atom]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(l,r)| l.time.to_bits()==r.time.to_bits()
        && l.current_a.to_bits()==r.current_a.to_bits() && l.weight==r.weight)
}
fn same_ops(a: &Operators, b: &Operators) -> bool {
    (0..2).all(|j| same_atoms(&a[j], &b[j]))
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CellAtom {current_a: f64, ticks: u32}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Size {id: String, side: f64, copies: u32, per_cell: Vec<CellAtom>}
impl Size {
    fn core(&self) -> SizeLaw {
        SizeLaw { id:self.id.clone(), side:self.side, copies:self.copies, per_cell:
            self.per_cell.iter().map(|a| ApertureAtom {current_a:a.current_a,ticks:a.ticks}).collect() }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {id:String, atoms:Vec<Atom>}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {id:String, operators:Operators, true_minus_reported_v:[f64;2]}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {window:Window, independently_qualified:bool}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    quadratic_time:bool, time_current_interaction:bool, common_route_qualified:bool,
    measured_apertures_qualified:bool, nuisance_law_qualified:bool,
    metal_nonlinearity_corrected:bool, achieved_sharing_and_matched_within_pair_laws:bool,
    independent_stable_active_contrasts:bool, common_fixture_and_current_window:bool,
    single_aperture_family_and_fraction_prequalified:bool, same_fraction_prequalified:bool,
    mixed_errors_prequalified:bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema:String, identity:Identity, model:Model, sizes:[Size;2], first_pair_v:[f64;2],
    references:Vec<Reference>, mixed:[Window;2], candidates:Vec<Candidate>, fraction:[f64;2],
    fixture_current_window_a:[f64;2], prior_k:Option<[f64;2]>, require_nonnegative_metal_linear:bool,
}
fn plan_status(s:MixturePlanStatus) -> &'static str {
    use MixturePlanStatus::*;
    match s { Issued=>"issued", Unqualified=>"unqualified", MetalCubicAliased=>"metal_cubic_aliased",
        OutsideFixtureCurrentWindow=>"outside_fixture_current_window", NoKParameterizedActiveLine=>"no_k_line",
        UnboundedActiveLine=>"unbounded_active_line", IncompatibleFirstPair=>"incompatible_first_pair",
        NuisanceNotDeterminedAtFixedK=>"nuisance_not_determined_at_fixed_k" }
}
fn prior_status(s:SharedStatus) -> &'static str {
    use SharedStatus::*;
    match s { Compatible=>"compatible",Incompatible=>"incompatible",PlanNotIssued=>"plan_not_issued",
        AcquisitionUnqualified=>"acquisition_unqualified",NonPointShortOutsideScope=>"non_point_reference_outside_scope" }
}
fn exact(x:&AlgebraicValue) -> Value {
    match x.exact() {
        ExactAlgebraic::Rational(q)=>json!({"rational_cf":q}),
        ExactAlgebraic::Quadratic {linear,constant,upper}=>json!({"quadratic_monic":
            {"linear_cf":linear,"constant_cf":constant,"upper_root":upper}}),
    }
}
fn exact_vec(a:&[AlgebraicValue]) -> Vec<Value> { a.iter().map(exact).collect() }
fn sha(b:&[u8])->String {format!("{:x}",Sha256::digest(b))}
fn encode(v:Value) -> Result<Vec<u8>> {
    let bytes=serde_json::to_vec(&v)?;
    // The same bound applies to parent files on replay; do not issue an
    // artifact that its own next stage cannot read back.
    if bytes.len()>1024*1024 {return Err("SHORT workflow artifact exceeds 1 MiB".into());}
    Ok(bytes)
}
impl Query {
    fn design(&self) -> Result<(SharedHardBandPlan,Vec<ThirdCandidate>)> {
        self.identity.verify()?;
        let m=&self.model;
        let d=MixtureDesign{first:self.sizes[0].core(),second:self.sizes[1].core(),references:
            self.references.iter().map(|v|ReferenceWindow {id:v.id.clone(),atoms:v.atoms.iter().map(Atom::to_core).collect()}).collect(),
            mixed_id:self.mixed[0].id.clone(), operators:to_ops(&self.mixed[0].operators), fraction:self.fraction,
            clock:ClockModel {quadratic_time:m.quadratic_time,time_current_interaction:m.time_current_interaction,
                common_route_qualified:m.common_route_qualified,measured_apertures_qualified:m.measured_apertures_qualified,
                nuisance_law_qualified:m.nuisance_law_qualified,metal_nonlinearity_corrected:m.metal_nonlinearity_corrected},
            fixture_current_window_a:self.fixture_current_window_a,prior_k:self.prior_k,
            require_nonnegative_metal_linear:self.require_nonnegative_metal_linear};
        let extra=AdditionalWindow{id:self.mixed[1].id.clone(),operators:to_ops(&self.mixed[1].operators)};
        let qualification=MixtureQualification{achieved_sharing_and_matched_within_pair_laws:m.achieved_sharing_and_matched_within_pair_laws,
            independent_stable_active_contrasts:m.independent_stable_active_contrasts,common_fixture_and_current_window:m.common_fixture_and_current_window,
            single_aperture_family_and_fraction_prequalified:m.single_aperture_family_and_fraction_prequalified};
        let p=issue_shared(&d,&extra,qualification,m.same_fraction_prequalified,&FirstPair{id:d.first.id.clone(),volts:self.first_pair_v})?
            .freeze_mixed_errors(std::array::from_fn(|i|MixedErrorOffsets{id:self.mixed[i].id.clone(),
                true_minus_reported_v:self.mixed[i].true_minus_reported_v}),m.mixed_errors_prequalified)?;
        let candidates=self.candidates.iter().map(|c|ThirdCandidate{id:c.window.id.clone(),
            operators:to_ops(&c.window.operators),true_minus_reported_v:c.window.true_minus_reported_v,
            independently_qualified:c.independently_qualified}).collect::<Vec<_>>();
        Ok((p,candidates))
    }
    fn freeze(&self) -> Result<(Vec<u8>, ThirdBank)> {
        if self.schema!=QUERY {return Err("Expected third SHORT freeze query".into());}
        let (p,candidates)=self.design()?;
        let status=plan_status(p.status());
        let bank=p.freeze_third_bank(&candidates)?;
        Ok((encode(json!({"schema":FROZEN,"query":self,"plan_status":status,
            "selection_rule":"Count strictly disjoint pairs of closed reported supports across original k islands. First registered maximizer; no selection when all counts are zero."}))?,bank))
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefRead {id:String, atoms:Vec<Atom>, volts:[f64;2]}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PriorRead {id:String, operators:Operators, reported_v:f64}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Second {id:String, copies:u32, singleton_per_cell:Vec<CellAtom>, array_per_cell:Vec<CellAtom>, volts:[[f64;2];2]}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prior {
    schema:String, identity:Identity, bank_sha256:String, references:Vec<RefRead>, mixed:[PriorRead;2],
    second:Option<Second>, still_qualified:bool,
}
impl Prior {
    fn readings(&self,q:&Query,bank_bytes:&[u8],schema:&str) -> Result<(Vec<RawBand>,[ReportedMixedShort;2],Option<SecondBands>)> {
        if self.schema!=schema || !q.identity.matches(&self.identity) || self.bank_sha256!=sha(bank_bytes) {
            return Err("Prior reads do not identify the frozen SHORT bank, clock and plane".into());
        }
        if self.references.len()!=q.references.len()
            || self.references.iter().map(|r|&r.id).collect::<BTreeSet<_>>().len()!=self.references.len() {
            return Err("Expected once each frozen reference".into());
        }
        let band=|v:[f64;2]|v.iter().all(|x|x.is_finite()) && v[0]<=v[1];
        if let Some(s)=&self.second {
            let size=&q.sizes[1];
            let matches=|v:&[CellAtom]| v.len()==size.per_cell.len() && v.iter().zip(&size.per_cell)
                .all(|(a,b)| a.current_a.to_bits()==b.current_a.to_bits() && a.ticks==b.ticks);
            if s.id!=size.id || s.copies!=size.copies || !matches(&s.singleton_per_cell)
                || !matches(&s.array_per_cell) || !s.volts.iter().all(|a|band(*a)) {
                return Err("Second-size raw or attained per-cell laws do not match the frozen contract".into());
            }
        }
        for r in &self.references {
            if !band(r.volts) || !q.references.iter().any(|w|w.id==r.id && same_atoms(&w.atoms,&r.atoms)) {
                return Err("Prior reference did not deliver its frozen ordered atoms".into());
            }
        }
        for r in &self.mixed {
            if !q.mixed.iter().any(|w|w.id==r.id && same_ops(&w.operators,&r.operators)) {
                return Err("Prior mixed read did not deliver its frozen ordered atoms".into());
            }
        }
        let refs=self.references.iter().map(|r|RawBand{id:r.id.clone(),volts:r.volts}).collect::<Vec<_>>();
        let old:[ReportedMixedShort;2]=std::array::from_fn(|i| ReportedMixedShort {id:self.mixed[i].id.clone(),reported_v:self.mixed[i].reported_v});
        let second=self.second.as_ref().map(|r|SecondBands{id:r.id.clone(),volts:r.volts});
        Ok((refs,old,second))
    }
    fn issue(&self,q:&Query,bank:ThirdBank,bank_bytes:&[u8]) -> Result<(Vec<u8>,IssuedThird)> {
        let (refs,old,second)=self.readings(q,bank_bytes,PRIOR)?;
        let issued=bank.issue(&refs,[&old[0],&old[1]],second.as_ref(),self.still_qualified)?;
        let k=issued.k_components().map(|v|v.iter().map(|a|exact_vec(a)).collect::<Vec<_>>());
        let forecasts=issued.candidates().iter().map(|f|{
            let bands=f.by_island.as_ref().map(|v|v.iter().map(|ends| ends.iter().map(|e|json!({
                "reported_v":exact(&e.reported_v),"actual_v":exact(&e.actual_v),
                "kappa":exact(&e.prior_witness.kappa),"fraction_b":exact(&e.prior_witness.fraction_b)
            })).collect::<Vec<_>>()).collect::<Vec<_>>());
            json!({"id":f.id,"reported_extrema_by_prior_island":bands,"separated_pairs":f.separated_pairs})
        }).collect::<Vec<_>>();
        let result=json!({"prior_status":prior_status(issued.prior_status()),"k_by_prior_island":k,"candidates":forecasts,
            "selected":issued.selected().map(|w| &w.id)});
        Ok((encode(json!({"schema":ISSUED,"query":q,"prior":self,"result":result,
            "scope":"Conditional hard sets from the supplied clock/route and the same physical fraction; an artifact digest does not establish when a real measurement became available."}))?,issued))
    }
}
#[derive(Deserialize)]
struct FrozenRead {query:Query}
#[derive(Deserialize)]
struct IssuedRead {query:Query,prior:Prior}
fn recover_bank(b:&[u8])->Result<(Query,ThirdBank)> {
    let FrozenRead{query}=serde_json::from_slice(b)?;
    let (canonical,bank)=query.freeze()?;
    if canonical!=b{return Err("Noncanonical or altered SHORT bank".into());}
    Ok((query,bank))
}
fn recover_issue(b:&[u8])->Result<(Query,IssuedThird)> {
    let IssuedRead{query,prior}=serde_json::from_slice(b)?;
    let (bank_bytes,bank)=query.freeze()?;
    let (canonical,issued)=prior.issue(&query,bank,&bank_bytes)?;
    if canonical!=b {return Err("Noncanonical or altered SHORT selection".into());}
    Ok((query,issued))
}

pub(super) fn run(cmd:&str,opts:&HashMap<String,String>)->Result<()> {
    let freeze=cmd=="freeze-iv-third-short-bank" || cmd=="freeze-iv-third-short-minimax";
    if opts.keys().any(|k|k!="--input" && k!="--out" && (freeze || k!="--prediction")) {
        return Err("Unknown third SHORT workflow option".into());
    }
    let load=|key:&str|read_frozen(Path::new(required(opts,key)?));
    let bytes=load("--input")?;
    let out=match cmd {
        "freeze-iv-third-short-minimax"=>minimax::freeze(&serde_json::from_slice::<Query>(&bytes)?)?.0,
        "issue-iv-third-short-minimax"=>minimax::issue_from_bytes(&load("--prediction")?,&bytes)?,
        "score-iv-third-short-minimax"=>score::score_as(&load("--prediction")?,&bytes,true)?,
        "freeze-iv-third-short-bank"=>serde_json::from_slice::<Query>(&bytes)?.freeze()?.0,
        "issue-iv-third-short-window"=>{
            let b=load("--prediction")?;
            let(q,bank)=recover_bank(&b)?;
            serde_json::from_slice::<Prior>(&bytes)?.issue(&q,bank,&b)?.0
        }
        "score-iv-third-short-window"=>score::score(&load("--prediction")?,&bytes)?,
        _=>return Err("Unknown third SHORT workflow command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&out)
}

#[cfg(test)]
#[path="iv_third_short_tests.rs"]
mod tests;
