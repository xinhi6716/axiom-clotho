//! Exact conditional scoring of **one** SHORT read with a qualified but unknown aperture.
//!
//! The first active size alone issues a joint fixture line: H(i)=r i+k i³,
//! r,k>=0, with the same local mean voltage for the singleton and its matched
//! parallel array. A second size has its own unrestricted within-pair local
//! mean; its unobserved contrast D is affine in k. Active-pair clock offsets
//! must be independently stable/corrected. SHORT linear impedance is a
//! separate total coefficient, not a hidden equality to the active fixture r.
//!
//! A square full-rank set of exact SHORT reference voltages makes all clock
//! nuisance coefficients affine in k. For the ONE remaining raw read the actual
//! operator is (1-p)A+pB with ONE p in a registered closed interval. A and B
//! are probability measures on paired achieved (t,i), not nominal means. For
//! each k the attainable raw voltages run continuously between the two
//! endpoint-fraction predictions. Considering their two possible orders gives
//! at most two closed k intervals; projecting preserves gaps unless they really
//! touch. Endpoints and interior membership are exact (binary64 inputs are
//! dyadics). No uncertainty model, rate of occurrence, or device transfer is
//! inferred. Multiple mixed reads, interval-valued reference rows, free
//! weights on individual atoms, and higher-dimensional nuisance sets require
//! different elimination; do not intersect independently scored packets.
//!
//! Issue before either size-two or SHORT voltage is observed. The later
//! profile is a *conditional diagnostic*, not a new independent prediction.
use super::{cf, dot, ex, f, inverse, moments, n, zero, Bracket, ClockAtom, ClockModel, ClockWindow, Exact, Mat, Rat, Row};
use crate::iv_multiplicity_aperture_moments::ApertureAtom;
use std::collections::{BTreeMap, BTreeSet};

type Span = [Rat; 2];

#[derive(Clone, Debug)]
pub struct SizeLaw {
    pub id: String,
    /// Distinct positive size labels; not an inferred geometric scaling law.
    pub side: f64,
    pub copies: u32,
    /// Matched actual per-cell distribution in this size's singleton and array.
    pub per_cell: Vec<ApertureAtom>,
}
#[derive(Clone, Debug)]
pub struct ReferenceWindow { pub id: String, pub atoms: Vec<ClockAtom> }

#[derive(Clone, Debug)]
pub struct MixtureDesign {
    pub first: SizeLaw,
    pub second: SizeLaw,
    pub references: Vec<ReferenceWindow>,
    pub mixed_id: String,
    pub operators: [Vec<ClockAtom>; 2],
    /// Fraction of the normalized second operator, not of its individual ticks.
    pub fraction: [f64; 2],
    pub clock: ClockModel,
    pub fixture_current_window_a: [f64; 2],
    /// Optional previously qualified finite k prior; never derived from the held packet.
    pub prior_k: Option<[f64; 2]>,
    /// Impose total SHORT linear coefficient minus fixture r >= 0 only when qualified.
    pub require_nonnegative_metal_linear: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct MixtureQualification {
    pub achieved_sharing_and_matched_within_pair_laws: bool,
    pub independent_stable_active_contrasts: bool,
    pub common_fixture_and_current_window: bool,
    pub single_aperture_family_and_fraction_prequalified: bool,
}
#[derive(Clone, Debug)]
pub struct FirstPair {
    pub id: String,
    /// Exact first-size singleton and array voltage, respectively.
    pub volts: [f64; 2],
}
#[derive(Clone, Debug)]
pub struct RawBand { pub id: String, pub volts: [f64; 2] }
#[derive(Clone, Debug)]
pub struct SecondBands {
    pub id: String,
    /// Independently allowed raw singleton and array bands; signed and asymmetric.
    pub volts: [[f64; 2]; 2],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixturePlanStatus {
    Issued, Unqualified, MetalCubicAliased, OutsideFixtureCurrentWindow,
    NoKParameterizedActiveLine, UnboundedActiveLine, IncompatibleFirstPair,
    NuisanceNotDeterminedAtFixedK,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixtureStatus {
    Compatible, Incompatible, PlanNotIssued, AcquisitionUnqualified, NonPointReferenceOutsideScope,
}
#[derive(Clone, Debug)]
struct Aff { a: Rat, b: Rat } // a+b*k
impl Aff {
    fn at(&self, k:&Rat)->Rat { self.a.add(&self.b.mul(k)) }
    fn sub(&self, x:&Self)->Self { Self{a:self.a.sub(&x.a), b:self.b.sub(&x.b)} }
    fn neg(&self)->Self { Self{a:n(0).sub(&self.a),b:n(0).sub(&self.b)} }
    fn mix(&self, x:&Self, p:&Rat)->Self {
        let d=x.sub(self);
        Self{a:self.a.add(&p.mul(&d.a)),b:self.b.add(&p.mul(&d.b))}
    }
}
fn live(a:&Span)->bool { a[0]<=a[1] }
fn in_span(k:&Rat,s:&Span)->bool { k>=&s[0] && k<=&s[1] }
fn valid_band(b:[f64;2])->bool { b[0].is_finite() && b[1].is_finite() && b[0]<=b[1] }
fn valid_id(s:&str)->bool { !s.is_empty() && s.len()<=128 && s.trim()==s && !s.chars().any(char::is_control) }
fn cap(s:&mut Span, g:&Aff, bound:&Rat)->bool {
    if zero(&g.b) {return g.a<=*bound && live(s);}
    let cut=bound.sub(&g.a).div(&g.b);
    if g.b>n(0) { if cut<s[1] {s[1]=cut;} } else if cut>s[0] {s[0]=cut;}
    live(s)
}
fn inside(s:&mut Span,g:&Aff,y:&Span)->bool {cap(s,g,&y[1]) && cap(s,&g.neg(),&n(0).sub(&y[0]))}
fn union(mut spans:Vec<Span>)->Vec<Span> {
    spans.sort_by(|a,b|a[0].cmp(&b[0]));
    let mut result:Vec<Span>=Vec::new();
    for s in spans {
        if let Some(c)=result.last_mut() {
            if s[0]<=c[1] { if s[1]>c[1] {c[1]=s[1].clone();} continue; }
        }
        result.push(s);
    }
    result
}
fn image(g:&Aff,s:&Span)->Span {
    let a=g.at(&s[0]); let b=g.at(&s[1]);
    if a<=b {[a,b]} else {[b,a]}
}
fn exact_span(s:&Span)->[Exact;2] { [cf(&s[0]),cf(&s[1])] }
fn bracket_span(s:&Span)->[Bracket;2] { [s[0].bracket(),s[1].bracket()] }
fn clock_row(id:&str,a:&[ClockAtom],cols:&[usize])->Result<Row,String> {
    let m=moments(&ClockWindow{id:id.to_string(),atoms:a.to_vec(),voltage_halfwidth_v:0.})?;
    Ok(cols.iter().map(|&i|m[i].clone()).collect())
}
#[derive(Clone, Debug)]
struct Law { single:Span, delta:Span, in_window:bool }
fn law(s:&SizeLaw,w:&Span)->Result<Law,String> {
    if !s.side.is_finite() || s.side<=0. || s.copies<2 || s.per_cell.is_empty() || s.per_cell.len()>128 {
        return Err("positive size, at least two copies, and 1..128 measured current/tick pairs required".into());
    }
    let m=n(i64::from(s.copies)); let mut mass=0i64;
    let mut a=n(0); let mut b=n(0); let mut ok=true;
    for v in &s.per_cell {
        if !v.current_a.is_finite() || v.ticks==0 {return Err("finite achieved current and positive tick count required".into());}
        let x=f(v.current_a); let t=i64::from(v.ticks);
        a=a.add(&n(t).mul(&x)); b=b.add(&n(t).mul(&x).mul(&x).mul(&x)); mass+=t;
        ok=ok && in_span(&x,w) && in_span(&m.mul(&x),w);
    }
    a=a.div(&n(mass)); b=b.div(&n(mass));
    Ok(Law{delta:[m.sub(&n(1)).mul(&a),m.mul(&m).mul(&m).sub(&n(1)).mul(&b)],single:[a,b],in_window:ok})
}
fn active_form(h:&Span,r:&Aff)->Aff { Aff{a:h[0].mul(&r.a),b:h[0].mul(&r.b).add(&h[1])} }

#[derive(Clone, Debug)]
struct Frozen {
    active_k:Span, r:Aff, d:Aff, first_single:Aff, first_v:Span, second_single:Aff,
    clock_rows:Mat, inv:Mat, g:Row, ops:[Row;2], p:Span, linear_slot:usize, passive_metal:bool,
}
#[derive(Clone, Debug)]
pub struct MixturePlan {
    pub status:MixturePlanStatus, ref_ids:Vec<String>, mixed_id:String, second_id:String, frozen:Option<Frozen>,
}
/// Freeze both candidate operators, every reference and the second-size current
/// law before release. The only target accepted here is the *first* active pair.
pub fn issue_mixture(d:&MixtureDesign,q:MixtureQualification,first:&FirstPair)->Result<MixturePlan,String> {
    let mut ids=BTreeSet::new();
    for id in [&d.first.id,&d.second.id,&d.mixed_id].into_iter().chain(d.references.iter().map(|x|&x.id)) {
        if !valid_id(id)||!ids.insert(id.as_str()) {return Err("distinct valid active/SHORT record IDs required".into());}
    }
    if first.id!=d.first.id || !first.volts.iter().all(|x|x.is_finite()) || d.first.side==d.second.side
        || !valid_band(d.fixture_current_window_a) || !valid_band(d.fraction) || d.fraction[0]<0. || d.fraction[1]>1.
        || d.prior_k.is_some_and(|b|!valid_band(b)) {
        return Err("first-size ID/points, distinct sizes, valid current/prior bands and a closed fraction in [0,1] required".into());
    }
    let mut cols=vec![0,1]; if d.clock.quadratic_time {cols.push(2);}
    let linear_slot=cols.len(); cols.push(3); if d.clock.time_current_interaction {cols.push(5);} cols.push(4);
    let m=cols.len()-1;
    if d.references.len()!=m {return Err("require exactly one fixed SHORT reference per nuisance coefficient and ONE mixed read".into());}
    let wind=d.fixture_current_window_a.map(f);
    let one=law(&d.first,&wind)?; let two=law(&d.second,&wind)?;
    let rows:Mat=d.references.iter().map(|w|clock_row(&w.id,&w.atoms,&cols)).collect::<Result<_,_>>()?;
    let ops=[clock_row(&d.mixed_id,&d.operators[0],&cols)?,clock_row(&d.mixed_id,&d.operators[1],&cols)?];
    let mut plan=MixturePlan{status:MixturePlanStatus::Unqualified,ref_ids:d.references.iter().map(|x|x.id.clone()).collect(),
        mixed_id:d.mixed_id.clone(),second_id:d.second.id.clone(),frozen:None};
    if !d.clock.metal_nonlinearity_corrected {plan.status=MixturePlanStatus::MetalCubicAliased;return Ok(plan);}
    if !(q.achieved_sharing_and_matched_within_pair_laws && q.independent_stable_active_contrasts && q.common_fixture_and_current_window
        && q.single_aperture_family_and_fraction_prequalified && d.clock.common_route_qualified
        && d.clock.measured_apertures_qualified && d.clock.nuisance_law_qualified) {return Ok(plan);}
    if !one.in_window || !two.in_window || !d.references.iter().map(|w|&w.atoms).chain(d.operators.iter())
        .flatten().all(|v|in_span(&f(v.current_a),&wind)) {
        plan.status=MixturePlanStatus::OutsideFixtureCurrentWindow;return Ok(plan);
    }
    if zero(&one.delta[0]) {plan.status=MixturePlanStatus::NoKParameterizedActiveLine;return Ok(plan);}
    let train=first.volts.map(f);
    let r=Aff{a:train[1].sub(&train[0]).div(&one.delta[0]),b:n(0).sub(&one.delta[1]).div(&one.delta[0])};
    let mut k=if let Some(b)=d.prior_k {[n(0).max(f(b[0])),f(b[1])]} else if r.b<n(0) {
        [n(0),n(0).sub(&r.a).div(&r.b)]
    } else {
        plan.status=if zero(&r.b)&&r.a<n(0) {MixturePlanStatus::IncompatibleFirstPair} else {MixturePlanStatus::UnboundedActiveLine};
        return Ok(plan);
    };
    if !live(&k)||!cap(&mut k,&r.neg(),&n(0)) {plan.status=MixturePlanStatus::IncompatibleFirstPair;return Ok(plan);}
    let nuisance:Mat=rows.iter().map(|row|row[..m].to_vec()).collect();
    let Some(inv)=inverse(&nuisance) else {plan.status=MixturePlanStatus::NuisanceNotDeterminedAtFixedK;return Ok(plan)};
    let g=rows.iter().map(|row|row[m].clone()).collect();
    plan.frozen=Some(Frozen{active_k:k,d:active_form(&two.delta,&r),first_single:active_form(&one.single,&r),
        first_v:train,second_single:active_form(&two.single,&r),r,clock_rows:rows,inv,g,ops,p:d.fraction.map(f),
        linear_slot,passive_metal:d.require_nonnegative_metal_linear});
    plan.status=MixturePlanStatus::Issued;Ok(plan)
}

#[derive(Clone, Debug)]
struct Conditional {
    f:Frozen, coeff:Vec<Aff>, law:[Aff;2], y:Span, second:Option<[Span;2]>,
    support:Vec<Span>, contrasts:Vec<Span>,
}
#[derive(Clone, Debug)]
pub struct MixtureProfile { pub status:MixtureStatus, data:Option<Conditional> }

impl MixturePlan {
    /// Marginal prior to looking at *any* SHORT or second-size voltage.
    pub fn first_only_k_cf(&self)->Option<[Exact;2]> {Some(exact_span(&self.frozen.as_ref()?.active_k))}
    pub fn first_only_contrast_cf(&self)->Option<[Exact;2]> {
        let f=self.frozen.as_ref()?; Some(exact_span(&image(&f.d,&f.active_k)))
    }
    /// The issued coupling, as [intercept,slope] of r(k) and then D(k).
    pub fn first_only_lines_cf(&self)->Option<[[Exact;2];2]> {
        let f=self.frozen.as_ref()?; Some([&f.r,&f.d].map(|x|[cf(&x.a),cf(&x.b)]))
    }

    /// Bind by issued IDs (reference order in this call is immaterial).
    /// Re-qualification means the *actual* current-sharing, route, clock terms,
    /// fixed reference operators and sole mixed-aperture family still obey the
    /// issue; IDs alone do not prove this. Every reference must have a point
    /// voltage. The mixed row and the optional second-size raw pair may use
    /// arbitrary finite closed signed bands; no statistical coverage is claimed.
    pub fn profile(&self,refs:&[RawBand],mixed:&RawBand,second:Option<&SecondBands>,still_qualified:bool)
        ->Result<MixtureProfile,String> {
        if !valid_band(mixed.volts) { return Err("finite ordered mixed SHORT band required".into()); }
        self.profile_exact_mixed_band(refs, &mixed.id, mixed.volts.map(f), second, still_qualified)
    }

    // A prequalified signed acquisition-error offset plus a reported binary64
    // value need not itself be binary64. Preserve this closed interval exactly.
    fn profile_exact_mixed_band(&self, refs:&[RawBand], mixed_id:&str, band:Span,
        second:Option<&SecondBands>, still_qualified:bool) -> Result<MixtureProfile,String> {
        if refs.len()!=self.ref_ids.len() || mixed_id!=self.mixed_id || !live(&band) ||
            second.is_some_and(|s|s.id!=self.second_id || !s.volts.iter().copied().all(valid_band)) {
            return Err("one registered mixed band, all fixed reference IDs and optional registered second-size pair required".into());
        }
        let mut index=BTreeMap::new();
        for r in refs {if !valid_band(r.volts)||index.insert(r.id.as_str(),r.volts).is_some() {
            return Err("distinct reference IDs with valid finite signed raw bands required".into());}}
        let points:Vec<[f64;2]>=self.ref_ids.iter().map(|id|index.get(id.as_str()).copied().ok_or("missing registered reference ID"))
            .collect::<Result<_,_>>()?;
        let hold=|status|Ok(MixtureProfile{status,data:None});
        let Some(z)=&self.frozen else{return hold(MixtureStatus::PlanNotIssued)};
        if !still_qualified {return hold(MixtureStatus::AcquisitionUnqualified);}
        if points.iter().any(|b|b[0]!=b[1]) {return hold(MixtureStatus::NonPointReferenceOutsideScope);}
        let y:Row=points.iter().map(|b|f(b[0])).collect();
        let mut coeff:Vec<Aff>=z.inv.iter().map(|a|Aff{a:dot(a,&y),b:n(0).sub(&dot(a,&z.g))}).collect();
        coeff.push(Aff{a:n(0),b:n(1)});
        let row_law=|row:&Row|Aff {
            a:row.iter().zip(&coeff).fold(n(0),|s,(x,c)|s.add(&x.mul(&c.a))),
            b:row.iter().zip(&coeff).fold(n(0),|s,(x,c)|s.add(&x.mul(&c.b))),
        };
        let laws=[row_law(&z.ops[0]),row_law(&z.ops[1])];
        let pends=[laws[0].mix(&laws[1],&z.p[0]),laws[0].mix(&laws[1],&z.p[1])];
        let second=second.map(|s|s.volts.map(|b|b.map(f)));
        let mut s=z.active_k.clone(); let mut ok=true;
        if z.passive_metal {ok=cap(&mut s,&z.r.sub(&coeff[z.linear_slot]),&n(0));}
        if let Some([v1,vm])=&second {
            let allowed_d=[vm[0].sub(&v1[1]),vm[1].sub(&v1[0])];
            ok=ok && inside(&mut s,&z.d,&allowed_d);
        }
        let mut parts=Vec::new();
        if ok {
            for (lo,hi) in [(&pends[0],&pends[1]),(&pends[1],&pends[0])] {
                let mut part=s.clone();
                if cap(&mut part,&lo.sub(hi),&n(0)) && cap(&mut part,lo,&band[1])
                    && cap(&mut part,&hi.neg(),&n(0).sub(&band[0])) {parts.push(part);}
            }
        }
        let support=union(parts);
        let contrasts=union(support.iter().map(|a|image(&z.d,a)).collect());
        let status=if support.is_empty() {MixtureStatus::Incompatible} else {MixtureStatus::Compatible};
        Ok(MixtureProfile{status,data:Some(Conditional{f:z.clone(),coeff,law:laws,y:band,second,support,contrasts})})
    }
}

/// A *single* realization of every supplied raw. Fields are exact signed
/// continued fractions. The local voltages are within-size means, not a
/// recovered absolute intrinsic curve or a relation between the two sizes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixtureWitness {
    pub kappa:Exact, pub fixture_r:Exact, pub fraction_b:Exact,
    /// In order o,b,(q),L,(e),k. L is total SHORT linear impedance.
    pub clock_coefficients:Vec<Exact>,
    /// Reconstructed in the frozen reference-ID order.
    pub fixed_short_volts:Vec<Exact>,
    pub endpoint_operator_volts:[Exact;2], pub mixed_short_v:Exact,
    pub first_pair_v:[Exact;2], pub first_local_mean_v:Exact,
    pub second_contrast_v:Exact, pub second_pair_v:[Exact;2], pub second_local_mean_v:Exact,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlindFractions { None, Closed([Exact;2]) }
impl Conditional {
    fn witness(&self,k:&Rat)->Option<MixtureWitness> {
        if !self.support.iter().any(|a|in_span(k,a)) {return None;}
        let z=&self.f; let theta:Row=self.coeff.iter().map(|v|v.at(k)).collect();
        let v=[self.law[0].at(k),self.law[1].at(k)];
        let dv=v[1].sub(&v[0]);
        let va=v[0].add(&z.p[0].mul(&dv)); let vb=v[0].add(&z.p[1].mul(&dv));
        let y=self.y[0].clone().max(va.min(vb));
        let p=if zero(&dv) {z.p[0].clone()} else {y.sub(&v[0]).div(&dv)};
        debug_assert!(in_span(&p,&z.p) && in_span(&y,&self.y));
        let value=z.d.at(k); let single=if let Some([a,b])=&self.second {
            a[0].clone().max(b[0].sub(&value))
        } else {z.second_single.at(k)};
        let second=[single.clone(),single.add(&value)];
        debug_assert!(self.second.as_ref().map_or(true,|t| in_span(&second[0],&t[0]) && in_span(&second[1],&t[1])));
        Some(MixtureWitness{kappa:cf(k),fixture_r:cf(&z.r.at(k)),fraction_b:cf(&p),clock_coefficients:ex(&theta),
            fixed_short_volts:z.clock_rows.iter().map(|r|cf(&dot(r,&theta))).collect(),
            endpoint_operator_volts:exact_span(&v),mixed_short_v:cf(&y),first_pair_v:exact_span(&z.first_v),
            first_local_mean_v:cf(&z.first_v[0].sub(&z.first_single.at(k))),second_contrast_v:cf(&value),
            second_pair_v:exact_span(&second),second_local_mean_v:cf(&single.sub(&z.second_single.at(k)))})
    }
    fn witness_d(&self,d:&Rat)->Option<MixtureWitness> {
        if !self.contrasts.iter().any(|s|in_span(d,s)) {return None;}
        if zero(&self.f.d.b) {self.witness(&self.support[0][0])} else {self.witness(&d.sub(&self.f.d.a).div(&self.f.d.b))}
    }
}

impl MixtureProfile {
    /// None = not scored (HOLD), Some(empty) = no common realization. All
    /// listed components are closed and maximally merged, not bounding hulls.
    pub fn k_components_cf(&self)->Option<Vec<[Exact;2]>> {
        Some(self.data.as_ref()?.support.iter().map(exact_span).collect())
    }
    pub fn contrast_components_cf(&self)->Option<Vec<[Exact;2]>> {
        Some(self.data.as_ref()?.contrasts.iter().map(exact_span).collect())
    }
    pub fn k_components(&self)->Option<Vec<[Bracket;2]>> {
        Some(self.data.as_ref()?.support.iter().map(bracket_span).collect())
    }
    pub fn contrast_components(&self)->Option<Vec<[Bracket;2]>> {
        Some(self.data.as_ref()?.contrasts.iter().map(bracket_span).collect())
    }
    /// Fractions in the issued p window for which the mixed raw voltage has
    /// zero slope in k *after the fixed references*. This does not say that the
    /// resulting constant lies inside the observed raw band.
    pub fn blind_fractions_cf(&self)->Option<BlindFractions> {
        let d=self.data.as_ref()?; let a=&d.law[0].b; let b=d.law[1].b.sub(a);
        if zero(&b) {return Some(if zero(a) {BlindFractions::Closed(exact_span(&d.f.p))} else {BlindFractions::None});}
        let p=n(0).sub(a).div(&b);
        Some(if in_span(&p,&d.f.p) {BlindFractions::Closed([cf(&p),cf(&p)])} else {BlindFractions::None})
    }
    /// Distinguish a physical rejection from a plan that did not issue using status.
    pub fn k_witness(&self,k:f64)->Result<Option<MixtureWitness>,String> {
        if !k.is_finite() {return Err("finite cubic candidate required".into());}
        Ok(self.data.as_ref().and_then(|d|d.witness(&f(k))))
    }
    pub fn contrast_witness(&self,x:f64)->Result<Option<MixtureWitness>,String> {
        if !x.is_finite() {return Err("finite contrast candidate required".into());}
        Ok(self.data.as_ref().and_then(|d|d.witness_d(&f(x))))
    }
    /// Includes exact non-binary64 endpoints; never score a rounded display surrogate.
    pub fn k_endpoint_witnesses(&self)->Option<Vec<[MixtureWitness;2]>> {
        let d=self.data.as_ref()?;Some(d.support.iter().map(|s|
            [d.witness(&s[0]).expect("attained lower k"),d.witness(&s[1]).expect("attained upper k")]).collect())
    }
    pub fn contrast_endpoint_witnesses(&self)->Option<Vec<[MixtureWitness;2]>> {
        let d=self.data.as_ref()?;Some(d.contrasts.iter().map(|s|
            [d.witness_d(&s[0]).expect("attained lower contrast"),d.witness_d(&s[1]).expect("attained upper contrast")]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(a:i64,b:i64)->Rat {n(a).div(&n(b))}
    fn atom(t:f64,i:f64,w:u32)->ClockAtom {ClockAtom{time:t,current_a:i,weight:w}}
    fn size(id:&str,side:f64,j:f64)->SizeLaw {SizeLaw{id:id.into(),side,copies:2,per_cell:vec![ApertureAtom{current_a:j,ticks:1}]}}
    fn qual()->MixtureQualification {MixtureQualification{achieved_sharing_and_matched_within_pair_laws:true,
        independent_stable_active_contrasts:true,common_fixture_and_current_window:true,single_aperture_family_and_fraction_prequalified:true}}
    fn setup()->(MixtureDesign,FirstPair,Vec<RawBand>,RawBand) {
        let ats=[(0.,-1.),(1.,-0.5),(3.,-1.),(4.,1.)];
        let vv=[31./16.,145./64.,-1357./128.,-233./16.];
        let windows=ats.iter().enumerate().map(|(j,&(t,i))|ReferenceWindow{id:format!("r{}",j),atoms:vec![atom(t,i,1)]}).collect();
        let refs=vv.iter().enumerate().map(|(j,x)|RawBand{id:format!("r{}",j),volts:[*x;2]}).collect();
        let d=MixtureDesign{first:size("first",1.,1.),second:size("second",2.,0.5),references:windows,mixed_id:"held".into(),
            operators:[vec![atom(2.,0.5,1)],vec![atom(15./8.,1./8.,4),atom(5./2.,2.,1)]],fraction:[0.,1.],
            fixture_current_window_a:[-2.,2.],prior_k:None,require_nonnegative_metal_linear:true,
            clock:ClockModel{quadratic_time:true,time_current_interaction:false,common_route_qualified:true,measured_apertures_qualified:true,
                nuisance_law_qualified:true,metal_nonlinearity_corrected:true}};
        (d,FirstPair{id:"first".into(),volts:[0.,7./8.]},refs,RawBand{id:"held".into(),volts:[143./128.;2]})
    }
    // Independent atom-by-atom forward calculation with an analytic null line.
    fn truth(k:&Rat)->Vec<Rat> {
        let d=k.sub(&q(1,16));
        [n(5),q(1,4),q(-189,128),n(3),q(1,16)].iter().zip([q(-1,4),q(-3,8),q(1,8),q(-5,4),n(1)].iter())
            .map(|(a,b)|a.add(&b.mul(&d))).collect()
    }
    fn raw(t:&[Rat],atoms:&[ClockAtom])->Rat {
        let mut s=n(0); let mut ticks=0i64;
        for a in atoms {
            let x=f(a.time); let j=f(a.current_a); let w=i64::from(a.weight); ticks+=w;
            let v=t[0].add(&t[1].mul(&x)).add(&t[2].mul(&x).mul(&x)).add(&t[3].mul(&j)).add(&t[4].mul(&j).mul(&j).mul(&j));
            s=s.add(&n(w).mul(&v));
        }
        s.div(&n(ticks))
    }
    fn verify_truth(d:&MixtureDesign,k:&Rat,w:&MixtureWitness,y:&Span) {
        let t=truth(k);
        let a=raw(&t,&d.operators[0]); let b=raw(&t,&d.operators[1]);
        assert_eq!(w.kappa,cf(k)); assert_eq!(w.clock_coefficients,ex(&t));
        assert_eq!(w.fixed_short_volts,d.references.iter().map(|v|cf(&raw(&t,&v.atoms))).collect::<Vec<_>>());
        assert_eq!(w.endpoint_operator_volts,[cf(&a),cf(&b)]);
        let p=d.fraction.map(f); let v0=a.add(&p[0].mul(&b.sub(&a))); let v1=a.add(&p[1].mul(&b.sub(&a)));
        let lo=v0.clone().min(v1.clone()).max(y[0].clone()); let hi=v0.max(v1).min(y[1].clone());
        assert!(lo<=hi); assert_eq!(w.mixed_short_v,cf(&lo));
        let mix=if a==b {p[0].clone()} else {lo.sub(&a).div(&b.sub(&a))};
        assert!(in_span(&mix,&p)); assert_eq!(w.fraction_b,cf(&mix));
        let r=q(7,8).sub(&n(7).mul(k));
        assert_eq!(w.fixture_r,cf(&r)); assert_eq!(w.first_local_mean_v,cf(&n(0).sub(&r).sub(k)));
        assert_eq!(w.second_contrast_v,cf(&q(1,2).mul(&r).add(&q(7,8).mul(k))));
    }

    #[test]
    fn exact_disconnected_physical_contrast_and_attained_nonbinary_endpoints() {
        let (d,first,mut refs,mix)=setup(); let plan=issue_mixture(&d,qual(),&first).unwrap();
        assert_eq!(plan.status,MixturePlanStatus::Issued);
        assert_eq!(plan.first_only_k_cf(),Some([cf(&n(0)),cf(&q(1,8))]));
        assert_eq!(plan.first_only_lines_cf(),Some([[cf(&q(7,8)),cf(&n(-7))],[cf(&q(7,16)),cf(&q(-21,8))]]));
        refs.reverse();
        let z=plan.profile(&refs,&mix,None,true).unwrap();
        assert_eq!(z.status,MixtureStatus::Compatible);
        let ks=vec![[n(0),q(3,64)],[q(47,496),q(1,8)]];
        let ds=vec![[q(7,64),q(749,3968)],[q(161,512),q(7,16)]];
        assert_eq!(z.k_components_cf().unwrap(),ks.iter().map(exact_span).collect::<Vec<_>>());
        assert_eq!(z.contrast_components_cf().unwrap(),ds.iter().map(exact_span).collect::<Vec<_>>());
        assert_eq!(z.blind_fractions_cf(),Some(BlindFractions::Closed([cf(&q(64,95)),cf(&q(64,95))])));
        assert!(z.k_witness(1./16.).unwrap().is_none() && z.contrast_witness(35./128.).unwrap().is_none());
        let y=mix.volts.map(f);
        for (s,w) in ks.iter().zip(z.k_endpoint_witnesses().unwrap()) {for j in 0..2 {verify_truth(&d,&s[j],&w[j],&y);}}
        for (s,w) in ds.iter().zip(z.contrast_endpoint_witnesses().unwrap()) {
            for j in 0..2 {assert_eq!(w[j].second_contrast_v,cf(&s[j]));
                verify_truth(&d,&q(7,16).sub(&s[j]).div(&q(21,8)),&w[j],&y);}
        }
        let edge=q(47,496).bracket();
        assert!(z.k_witness(edge[0].unwrap()).unwrap().is_none());
        assert!(z.k_witness(edge[1].unwrap()).unwrap().is_some());
    }
    #[test]
    fn closed_touching_blind_read_and_singleton_extrema() {
        let (d,first,refs,mut mix)=setup(); let plan=issue_mixture(&d,qual(),&first).unwrap();
        let c=141./128.0_f64;
        for (lo,count) in [(f64::from_bits(c.to_bits()+1),2),(c,1),(f64::from_bits(c.to_bits()-1),1)] {
            mix.volts=[lo,145./128.]; let z=plan.profile(&refs,&mix,None,true).unwrap();
            assert_eq!(z.k_components_cf().unwrap().len(),count);
            assert_eq!(z.k_witness(1./16.).unwrap().is_some(),count==1);
        }
        mix.volts=[c;2]; let z=plan.profile(&refs,&mix,None,true).unwrap();
        let w=z.k_witness(1./32.).unwrap().unwrap();
        assert_eq!(w.fraction_b,cf(&q(64,95)));assert_eq!(w.mixed_short_v,cf(&q(141,128)));
        assert_eq!(z.k_witness(1./16.).unwrap().unwrap().fraction_b,cf(&n(0)));
        for (p,k) in [(0.,q(3,64)),(1.,q(47,496))] {
            let mut small=d.clone(); small.fraction=[p,p]; mix.volts=[143./128.;2];
            let out=issue_mixture(&small,qual(),&first).unwrap().profile(&refs,&mix,None,true).unwrap();
            assert_eq!(out.k_components_cf().unwrap(),vec![[cf(&k),cf(&k)]]);
            assert_eq!(out.k_endpoint_witnesses().unwrap()[0][0].fraction_b,cf(&f(p)));
        }
    }
    #[test]
    fn independent_raw_and_mixture_grid_no_assumed_endpoint_fraction_or_hull() {
        let (mut d,first,refs,mut mix)=setup();
        for bounds in [[0.,1.],[0.125,0.875],[0.5,0.5],[0.,0.25]] {
            d.fraction=bounds; let z=issue_mixture(&d,qual(),&first).unwrap();
            for yy in [[143./128.;2],[143./128.,145./128.],[140./128.,141./128.],[1.0625,1.073],[-1.,-0.5]] {
                mix.volts=yy;let s=z.profile(&refs,&mix,None,true).unwrap(); let y=yy.map(f);
                let p=bounds.map(f);
                for j in 0..=64 {
                    let k=q(j,512);let tt=truth(&k);let a=raw(&tt,&d.operators[0]);let b=raw(&tt,&d.operators[1]);
                    let d0=a.add(&p[0].mul(&b.sub(&a))); let d1=a.add(&p[1].mul(&b.sub(&a)));
                    let expected=d0.clone().min(d1.clone())<=y[1] && d0.max(d1)>=y[0];
                    let w=s.k_witness(j as f64/512.).unwrap();assert_eq!(w.is_some(),expected);
                    if let Some(w)=w {verify_truth(&d,&k,&w,&y);}
                }
            }
        }
    }
    #[test]
    fn sign_reverse_both_active_and_short_raws_preserves_k_and_reverses_d() {
        let (mut d,mut first,mut refs,mut mix)=setup();
        for s in [&mut d.first,&mut d.second] {for a in &mut s.per_cell {a.current_a=-a.current_a;}}
        for row in d.references.iter_mut().map(|r|&mut r.atoms).chain(d.operators.iter_mut()) {for a in row {a.current_a=-a.current_a;}}
        for r in &mut refs {r.volts=[-r.volts[0];2];} mix.volts=[-143./128.;2]; first.volts=[0.,-7./8.];
        let z=issue_mixture(&d,qual(),&first).unwrap().profile(&refs,&mix,None,true).unwrap();
        assert_eq!(z.k_components_cf().unwrap(),vec![exact_span(&[n(0),q(3,64)]),exact_span(&[q(47,496),q(1,8)])]);
        assert_eq!(z.contrast_components_cf().unwrap(),vec![exact_span(&[q(-7,16),q(-161,512)]),exact_span(&[q(-749,3968),q(-7,64)])]);
        let w=z.contrast_witness(-7./16.).unwrap().unwrap();
        assert_eq!(w.fixture_r,cf(&q(7,8))); assert_eq!(w.mixed_short_v,cf(&q(-143,128)));
    }
    #[test]
    fn second_pair_needs_same_k_not_independent_marginal_witnesses() {
        let (d,first,refs,mix)=setup();let z=issue_mixture(&d,qual(),&first).unwrap();
        let mut s=SecondBands{id:"second".into(),volts:[[-1.;2],[-1.+35./128.;2]]};
        // Its contrast is admitted by the issued first-size line alone.
        assert!(in_span(&q(35,128),&image(&z.frozen.as_ref().unwrap().d,&z.frozen.as_ref().unwrap().active_k)));
        let bad=z.profile(&refs,&mix,Some(&s),true).unwrap();
        assert_eq!(bad.status,MixtureStatus::Incompatible); assert_eq!(bad.k_components_cf(),Some(vec![]));
        // A different genuinely signed asymmetric pair admits the upper-k branch only.
        s.volts=[[-1.,-127./128.],[-7./8.,-27./32.]];
        let yes=z.profile(&refs,&mix,Some(&s),true).unwrap();
        assert_eq!(yes.status,MixtureStatus::Compatible);assert_eq!(yes.k_components_cf().unwrap().len(),1);
        let k=7./64.; let w=yes.k_witness(k).unwrap().unwrap();
        let d=q(7,16).sub(&q(21,8).mul(&f(k)));
        let one=n(-1).max(q(-7,8).sub(&d));
        assert_eq!(w.second_pair_v,[cf(&one),cf(&one.add(&d))]);
    }
    #[test]
    fn constant_contrast_projects_to_one_attained_point_while_k_still_has_gap() {
        let (mut d,first,refs,mix)=setup();d.second.per_cell=d.first.per_cell.clone();
        let p=issue_mixture(&d,qual(),&first).unwrap();
        let z=p.profile(&refs,&mix,None,true).unwrap();
        assert_eq!(z.k_components_cf().unwrap().len(),2);
        assert_eq!(z.contrast_components_cf().unwrap(),vec![[cf(&q(7,8)),cf(&q(7,8))]]);
        assert!(z.contrast_witness(7./8.).unwrap().is_some());assert!(z.contrast_witness(1.).unwrap().is_none());
        assert_eq!(z.contrast_endpoint_witnesses().unwrap().len(),1);
    }
    #[test]
    fn single_blind_raw_and_passive_metal_are_distinct_from_empty_prior() {
        let (mut d,first,refs,mut mix)=setup();
        d.operators=[d.references[0].atoms.clone(),d.references[0].atoms.clone()];
        mix.volts=refs[0].volts;
        let p=issue_mixture(&d,qual(),&first).unwrap();let z=p.profile(&refs,&mix,None,true).unwrap();
        assert_eq!(z.k_components_cf().unwrap(),vec![exact_span(&[n(0),q(1,8)])]);
        assert_eq!(z.blind_fractions_cf(),Some(BlindFractions::Closed(exact_span(&[n(0),n(1)]))));
        mix.volts=[0.;2]; assert_eq!(p.profile(&refs,&mix,None,true).unwrap().status,MixtureStatus::Incompatible);
        // An arbitrarily changed total linear coefficient is permitted ONLY when
        // L-r>=0 was not declared. Shift every raw by -4 E[i] for one packet.
        let (mut d,first,mut refs,mut mix)=setup();
        for (w,r) in d.references.iter().zip(&mut refs) {r.volts=[r.volts[0]-4.*w.atoms[0].current_a;2];}
        mix.volts=[mix.volts[0]-2.;2];
        let no=issue_mixture(&d,qual(),&first).unwrap().profile(&refs,&mix,None,true).unwrap(); assert_eq!(no.status,MixtureStatus::Incompatible);
        d.require_nonnegative_metal_linear=false;
        let yes=issue_mixture(&d,qual(),&first).unwrap().profile(&refs,&mix,None,true).unwrap();assert_eq!(yes.k_components_cf().unwrap().len(),2);
    }
    #[test]
    fn malformed_receipts_scope_holds_and_zero_mass_do_not_produce_a_forecast() {
        let (mut d,first,mut r,mut b)=setup();
        let p=issue_mixture(&d,qual(),&first).unwrap();let hold=p.profile(&r,&b,None,false).unwrap();
        assert_eq!(hold.status,MixtureStatus::AcquisitionUnqualified);assert_eq!(hold.k_components_cf(),None);
        r[0].volts=[1.,1.01]; assert_eq!(p.profile(&r,&b,None,true).unwrap().status,MixtureStatus::NonPointReferenceOutsideScope);
        r[0].id=r[1].id.clone();assert!(p.profile(&r,&b,None,true).is_err()); b.id="first".into(); assert!(p.profile(&r,&b,None,true).is_err());
        let mut q=qual();q.single_aperture_family_and_fraction_prequalified=false;
        assert_eq!(issue_mixture(&d,q,&first).unwrap().status,MixturePlanStatus::Unqualified);
        d.clock.metal_nonlinearity_corrected=false; assert_eq!(issue_mixture(&d,qual(),&first).unwrap().status,MixturePlanStatus::MetalCubicAliased);
        d.clock.metal_nonlinearity_corrected=true; d.fixture_current_window_a=[-1.,1.];
        assert_eq!(issue_mixture(&d,qual(),&first).unwrap().status,MixturePlanStatus::OutsideFixtureCurrentWindow);
        d.fixture_current_window_a=[-2.,2.];d.references[1].atoms=d.references[0].atoms.clone();
        assert_eq!(issue_mixture(&d,qual(),&first).unwrap().status,MixturePlanStatus::NuisanceNotDeterminedAtFixedK);
        d.operators[0][0].weight=0;assert!(issue_mixture(&d,qual(),&first).is_err());
        let (mut d,first,_,_)=setup();d.prior_k=Some([-2.,-1.]);assert_eq!(issue_mixture(&d,qual(),&first).unwrap().status,MixturePlanStatus::IncompatibleFirstPair);
        d.prior_k=None;d.first.per_cell[0].current_a=0.;assert_eq!(issue_mixture(&d,qual(),&first).unwrap().status,MixturePlanStatus::NoKParameterizedActiveLine);
    }
}

#[path = "iv_short_shared_mixture.rs"]
pub mod shared_mixture;
