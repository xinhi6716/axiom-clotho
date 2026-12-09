//! Predict two *withheld* standards with one common additive lead.
//!
//! Training consists exclusively of raw, same-size, 1-cell/parallel-array
//! terminal measurements. At attained per-cell current j every reading with
//! m active cells is V = U_L(j) + H(m*j), H(q) = r*q + k*q³, r,k >= 0.
//! Within a size and j the unknown local voltage U_L(j) is shared, including
//! when the same current is repeated. It need not be known or affine across j.
//! The two held values are a corrected metal SHORT S = H(t) and a *different*
//! size's D = V_array(m*j) - V_single(j). Its local voltage cancels within the
//! held pair; the two sizes need not have the same local cell voltage.
//!
//! For a fixed lead, every raw voltage band gives an interval for U_L(j).
//! These intervals intersect exactly when each lower bound is no greater
//! than every upper bound. This gives a closed polygon in (r,k). A nonzero
//! calibration pair bounds both nonnegative coefficients from the raw data,
//! without a fitted SHORT, a second-size label, or an arbitrary search grid.
//! The joint (S,D) support is its affine image, often smaller than the
//! rectangle of marginal projections. Point and segment images are allowed.
//!
//! The claims require independently qualified current sharing, state,
//! temperature, sense plane and common route, a cubic drop on the complete
//! attained aperture, and Cartesian hard raw-voltage bands. A SHORT bypassing
//! cell contacts cannot certify them. A failed held transfer does not identify
//! which physical prerequisite failed. Independent acquisition and timing
//! are external facts, not proved by distinct record IDs.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponBand};
use std::collections::{BTreeMap, BTreeSet};

type Point = [Rat; 2];
type Span = [Rat; 2];
type Bracket = [Option<f64>; 2];
type Exact = (bool, Vec<String>);

/// Frozen registration for the reference L×1 and parallel L×m pair.
/// The actual signed total on the array must equal m times the actual
/// signed singleton current *exactly*. A nominal source setting is not
/// enough. Here both readings must be on the same local state/law at j.
#[derive(Clone, Debug)]
pub struct ParallelRegistration {
    pub id: String,
    pub side: f64,
    pub copies: u32,
    pub single_current_a: f64,
    pub array_total_a: f64,
    pub qualified: bool,
}

#[derive(Clone, Debug)]
pub struct ParallelCalibration {
    pub registration: ParallelRegistration,
    pub single_terminal_v: [f64; 2],
    pub array_terminal_v: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct ShortRegistration {
    pub id: String,
    pub total_current_a: f64,
    /// Same transfer path and sense plane, known metal drop removed, same
    /// fixture state. A differently wired short is not interchangeable.
    pub qualified: bool,
}

/// No held voltage appears in a design.
#[derive(Clone, Debug)]
pub struct HeldStandardsDesign {
    pub short: ShortRegistration,
    pub second: ParallelRegistration,
}

#[derive(Clone, Debug)]
pub struct HeldStandardsObserved {
    pub short: ShortRegistration,
    pub corrected_short_v: [f64; 2],
    pub second: ParallelCalibration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandardsStatus { Issued, CalibrationIncompatible, Hold }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standard { MetalShort, SecondSizeContrast }
impl Standard {
    fn index(self) -> usize {
        match self { Self::MetalShort => 0, Self::SecondSizeContrast => 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointStandardsRelation {
    JointlyCompatible,
    /// Each held band intersects its own projection, but not at one (r,k).
    MarginalsOnly,
    ShortOutside,
    SecondOutside,
    BothOutside,
    NoPrediction,
}

/// Directed numeric displays of a *single* joint witness. The ordered
/// voltage pair is [corrected SHORT, array minus singleton at held size].
#[derive(Clone, Debug, PartialEq)]
pub struct StandardsVertex {
    pub lead: [Bracket; 2],
    pub voltages_v: [Bracket; 2],
}

#[derive(Clone, Debug)]
pub struct JointStandardsScore {
    pub relation: JointStandardsRelation,
    /// Sharp second-size contrast conditional on the delayed SHORT alone.
    pub second_if_short_v: Option<LeadCouponBand>,
    /// Sharp SHORT conditional on the delayed second-size pair alone.
    pub short_if_second_v: Option<LeadCouponBand>,
    pub witness: Option<StandardsVertex>,
    witness_exact: Option<[Rat; 4]>,
}

impl JointStandardsScore {
    /// Signed continued fractions of [r, k, SHORT, second-size contrast].
    pub fn witness_cf(&self) -> Option<[Exact; 4]> {
        let w = self.witness_exact.as_ref()?;
        Some(std::array::from_fn(|i| cf(&w[i])))
    }
}

#[derive(Clone, Debug)]
pub struct HeldStandardsForecast {
    pub status: StandardsStatus,
    pub reason: &'static str,
    design: HeldStandardsDesign,
    rows: [Point; 2],
    polygon: Vec<Point>,
}

fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn z() -> Rat { Rat::from_i64(0) }
fn neg(x: &Rat) -> Rat { z().sub(x) }
fn drop(q: Rat) -> Point { let cube = q.mul(&q).mul(&q); [q, cube] }
fn difference(a: &Point, b: &Point) -> Point { [a[0].sub(&b[0]), a[1].sub(&b[1])] }
fn at(p: &Point, row: &Point) -> Rat { row[0].mul(&p[0]).add(&row[1].mul(&p[1])) }
fn id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.trim() == s && !s.chars().any(char::is_control)
}
fn valid_band(v: [f64; 2]) -> bool { v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] }
fn display(v: Span) -> LeadCouponBand { LeadCouponBand { lower: v[0].bracket(), upper: v[1].bracket() } }
fn diff_band(a: &Span, b: &Span) -> Span { [a[0].sub(&b[1]), a[1].sub(&b[0])] }
fn summary(p: &Point, h: &[Point; 2]) -> [Rat; 4] {
    [p[0].clone(), p[1].clone(), at(p, &h[0]), at(p, &h[1])]
}
fn vertex(v: &[Rat; 4]) -> StandardsVertex {
    StandardsVertex { lead: [v[0].bracket(), v[1].bracket()], voltages_v: [v[2].bracket(),v[3].bracket()] }
}
fn projection(poly: &[Point], row: &Point) -> Option<Span> {
    let mut vals = poly.iter().map(|p| at(p, row));
    let lo = vals.next()?;
    let mut x = [lo.clone(), lo];
    for v in vals {
        if v < x[0] { x[0] = v; } else if x[1] < v { x[1] = v; }
    }
    Some(x)
}
fn restrict(poly: &[Point], row: &Point, span: &Span) -> Vec<Point> {
    let upper = clip_closed(poly, &row[0], &row[1], &span[1]);
    clip_closed(&upper, &neg(&row[0]), &neg(&row[1]), &neg(&span[0]))
}
fn pvalid(r: &ParallelRegistration) -> bool {
    id(&r.id) && r.side.is_finite() && r.side > 0. && r.copies >= 2
        && r.single_current_a.is_finite() && r.array_total_a.is_finite()
}
fn svalid(s: &ShortRegistration) -> bool { id(&s.id) && s.total_current_a.is_finite() }
fn matched(r: &ParallelRegistration) -> bool {
    f(r.single_current_a).mul(&Rat::from_i64(i64::from(r.copies))) == f(r.array_total_a)
}
fn same(a: f64, b: f64) -> bool { a.to_bits() == b.to_bits() }
fn bound_single(volts: &mut BTreeMap<Rat, Span>, t: Rat, mut v: Span) -> bool {
    if let Some(old) = volts.get(&t) {
        v[0] = v[0].clone().max(old[0].clone());
        v[1] = v[1].clone().min(old[1].clone());
    }
    if v[1] < v[0] { return false; }
    volts.insert(t, v);
    true
}

/// Fit on one common source size only and freeze a joint *future* query.
/// No SHORT or second-size measurement is accepted for fitting. If all
/// calibration currents are zero the unbounded lead is not silently given
/// a finite prior. A wrong attained-current match or size gives HOLD.
/// One to 64 raw pairs; IDs must be distinct from each other and the holds.
pub fn issue_held_standards(
    training: &[ParallelCalibration], design: &HeldStandardsDesign, common_fixture_qualified: bool,
) -> Result<HeldStandardsForecast, String> {
    let s = &design.short;
    let d = &design.second;
    if training.is_empty() || training.len() > 64 || !svalid(s) || !pvalid(d) {
        return Err("need 1..64 training pairs and finite named held registrations".into());
    }
    let mut ids = BTreeSet::new();
    ids.insert(s.id.as_str());
    if !ids.insert(d.id.as_str()) { return Err("held standards share a record ID".into()); }
    for c in training {
        if !pvalid(&c.registration) || !valid_band(c.single_terminal_v) || !valid_band(c.array_terminal_v)
            || !ids.insert(c.registration.id.as_str()) {
            return Err("need distinct record IDs, two or more copies, and finite ordered raw voltage bands".into());
        }
    }
    let h = [drop(f(s.total_current_a)), difference(&drop(f(d.array_total_a)), &drop(f(d.single_current_a)))];
    let mut out = HeldStandardsForecast { status: StandardsStatus::Hold, reason: "unqualified_transfer",
        design: design.clone(), rows: h, polygon: vec![] };
    if !common_fixture_qualified || !s.qualified || !d.qualified || training.iter().any(|x| !x.registration.qualified) {
        return Ok(out);
    }
    if !matched(d) || training.iter().any(|x| !matched(&x.registration)) {
        out.reason = "achieved_single_and_array_currents_do_not_match"; return Ok(out);
    }
    let train_side = training[0].registration.side;
    if train_side == d.side || training.iter().any(|e| e.registration.side != train_side) {
        out.reason = "training_not_one_size_or_second_size_not_held_out"; return Ok(out);
    }
    fn conflict(mut f: HeldStandardsForecast, why: &'static str) -> HeldStandardsForecast {
        f.status = StandardsStatus::CalibrationIncompatible; f.reason = why; f
    }

    // Group readings at the same achieved j. Repeated raw bands for the same
    // multiplicity/bias constrain a shared voltage; intersect before projection.
    let mut groups: BTreeMap<Rat, BTreeMap<Rat,Span>> = BTreeMap::new();
    let mut maxima: Option<Point> = None;
    for c in training {
        let reg = &c.registration;
        let j = f(reg.single_current_a);
        let t = f(reg.array_total_a);
        let single = c.single_terminal_v.map(f);
        let array = c.array_terminal_v.map(f);
        let g = groups.entry(j.clone()).or_default();
        if !bound_single(g, j.clone(), single.clone()) || !bound_single(g, t.clone(), array.clone()) {
            return Ok(conflict(out,"inconsistent_replicates_at_same_achieved_cell_current"));
        }
        if j == z() { continue; }
        let (a,b,v,w) = if j > z() { (t,j,array,single) } else { (j,t,single,array) };
        let row = difference(&drop(a), &drop(b));
        let u = v[1].sub(&w[0]);
        if u < z() { return Ok(conflict(out,"raw_pair_excludes_any_nonnegative_cubic_drop")); }
        // Positive coefficients, no division by rounded input differences.
        let point = [u.div(&row[0]), u.div(&row[1])];
        maxima = Some(match maxima { None => point, Some(old) =>
            std::array::from_fn(|i| old[i].clone().min(point[i].clone()))
        });
    }
    let Some([r,k]) = maxima else { out.reason = "zero_only_calibration_does_not_bound_lead"; return Ok(out); };
    let mut poly = vec![[z(),z()],[r.clone(),z()],[r,k.clone()],[z(),k]];
    poly.dedup();
    if poly.len() > 1 && poly.first() == poly.last() { poly.pop(); }
    for g in groups.values() {
        let raw: Vec<_> = g.iter().map(|(q,v)| (drop(q.clone()),v)).collect();
        for (i,(a,v)) in raw.iter().enumerate() {
            for (b,w) in raw.iter().skip(i+1) {
                // For both currents, one U must belong to the two raw
                // intervals shifted by their respective H. All 1D intervals
                // intersect simultaneously iff every pair intersects.
                poly = restrict(&poly, &difference(b,a), &diff_band(w,v));
                if poly.is_empty() { return Ok(conflict(out,"no_common_lead_and_local_voltages")); }
            }
        }
    }
    out.status = StandardsStatus::Issued; out.reason = "trained_without_either_held_standard"; out.polygon = poly;
    Ok(out)
}

impl HeldStandardsForecast {
    /// The convex hull of the simultaneous mapped points is exact. Some may
    /// coincide or be redundant when the linear image has dimension < 2.
    pub fn joint_vertices(&self) -> Vec<StandardsVertex> {
        self.polygon.iter().map(|p| vertex(&summary(p, &self.rows))).collect()
    }
    /// Exact signed continued fractions for one simultaneous vertex
    /// [r, k, SHORT, second-size array-minus-single].
    pub fn joint_vertex_cf(&self, index: usize) -> Option<[Exact; 4]> {
        let w = summary(self.polygon.get(index)?, &self.rows);
        Some(std::array::from_fn(|i| cf(&w[i])))
    }
    pub fn marginal_v(&self, standard: Standard) -> Option<LeadCouponBand> {
        projection(&self.polygon, &self.rows[standard.index()]).map(display)
    }
    pub fn marginal_endpoint_cf(&self, standard: Standard, upper: bool) -> Option<Exact> {
        Some(cf(&projection(&self.polygon, &self.rows[standard.index()])?[usize::from(upper)]))
    }
    /// Joint conditional scoring without refitting. Raw held single/array-
    /// terminal voltages are projected only at this point; the frozen bias,
    /// geometry, row identity and qualification must still match. NoPrediction
    /// is not exclusion. Conditioning projections are returned separately.
    pub fn score_joint(&self, held: &HeldStandardsObserved) -> Result<JointStandardsScore,String> {
        let sr = &held.short; let dr = &held.second.registration;
        let sd = &self.design.short; let dd = &self.design.second;
        if !svalid(sr) || !pvalid(dr) || !valid_band(held.corrected_short_v)
            || !valid_band(held.second.single_terminal_v) || !valid_band(held.second.array_terminal_v) {
            return Err("malformed delayed standard registration or voltage band".into());
        }
        if sr.id != sd.id || dr.id != dd.id || !same(sr.total_current_a, sd.total_current_a)
            || dr.copies != dd.copies || !same(dr.side,dd.side) || !same(dr.single_current_a,dd.single_current_a)
            || !same(dr.array_total_a,dd.array_total_a) {
            return Err("delayed records do not match frozen standard identities or attained coordinates".into());
        }
        let mut report = JointStandardsScore { relation: JointStandardsRelation::NoPrediction, second_if_short_v: None,
            short_if_second_v: None, witness: None, witness_exact: None };
        if !sr.qualified || !dr.qualified || self.status != StandardsStatus::Issued { return Ok(report); }
        let short = held.corrected_short_v.map(f);
        let second = diff_band(&held.second.array_terminal_v.map(f), &held.second.single_terminal_v.map(f));
        let a = restrict(&self.polygon, &self.rows[0], &short);
        let b = restrict(&self.polygon, &self.rows[1], &second);
        report.second_if_short_v = projection(&a, &self.rows[1]).map(display);
        report.short_if_second_v = projection(&b, &self.rows[0]).map(display);
        report.relation = match (a.is_empty(),b.is_empty()) {
            (true,true) => JointStandardsRelation::BothOutside,
            (true,false) => JointStandardsRelation::ShortOutside,
            (false,true) => JointStandardsRelation::SecondOutside,
            (false,false) => {
                let both = restrict(&a,&self.rows[1],&second);
                if let Some(p) = both.first() {
                    let w = summary(p,&self.rows);
                    report.witness = Some(vertex(&w)); report.witness_exact = Some(w);
                    JointStandardsRelation::JointlyCompatible
                } else { JointStandardsRelation::MarginalsOnly }
            }
        };
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use JointStandardsRelation::*;
    fn pair(id: &str, side:f64, copies:u32, j:f64) -> ParallelRegistration {
        ParallelRegistration { id:id.into(),side,copies,single_current_a:j,array_total_a:f64::from(copies)*j,qualified:true }
    }
    fn raw(registration:ParallelRegistration, single_terminal_v:[f64;2], array_terminal_v:[f64;2])
        -> ParallelCalibration {
        ParallelCalibration {registration,single_terminal_v,array_terminal_v}
    }
    fn design() -> HeldStandardsDesign {
        HeldStandardsDesign { short:ShortRegistration{id:"metal".into(),total_current_a:1.,qualified:true},
            second:pair("unseen-red",2.,2,0.25) }
    }
    fn train(e:f64) -> Vec<ParallelCalibration> {
        let d=237./1024.;
        vec![raw(pair("larger",1.,2,3./8.),[1.;2],[1.+d-e,1.+d+e]),
             raw(pair("smaller",1.,2,0.5),[-2.;2],[-2.+463./1024.,-2.+561./1024.])]
    }
    fn observe(d:&HeldStandardsDesign,s:[f64;2],v:[f64;2])->HeldStandardsObserved{
        HeldStandardsObserved {short:d.short.clone(),corrected_short_v:s,
            second:raw(d.second.clone(),[4.;2],[4.+v[0],4.+v[1]])}
    }
    fn shown(lo:f64,hi:f64)->Option<LeadCouponBand>{Some(display([f(lo),f(hi)]))}
    #[test]
    fn two_withheld_standards_trace_a_segment_not_a_rectangle(){
        let d=design();let issue=issue_held_standards(&train(0.),&d,true).unwrap();
        let (sl,sh)=(319./512.,321./512.);let (dl,dh)=(141./2048.,211./2048.);
        assert_eq!(issue.status,StandardsStatus::Issued);
        assert_eq!(issue.joint_vertices().len(),2);
        assert_eq!(issue.marginal_v(Standard::MetalShort),shown(sl,sh));
        assert_eq!(issue.marginal_v(Standard::SecondSizeContrast),shown(dl,dh));
        for v in &issue.joint_vertices(){
            let s=v.voltages_v[0][0].unwrap();let delta=v.voltages_v[1][0].unwrap();
            assert_eq!(4.*delta+35.*s,36.*79./128.);
        }
        let mixed=issue.score_joint(&observe(&d,[sl;2],[dl;2])).unwrap();
        assert_eq!(mixed.relation,MarginalsOnly);
        assert_eq!(mixed.second_if_short_v,shown(dh,dh));
        assert_eq!(mixed.short_if_second_v,shown(sh,sh));
        assert!(mixed.witness.is_none());
        for (s,v) in [(sl,dh),(sh,dl),((sl+sh)/2.,(dl+dh)/2.)] {
            let result=issue.score_joint(&observe(&d,[s;2],[v;2])).unwrap();
            assert_eq!(result.relation,JointlyCompatible);
            let exact=result.witness_cf().unwrap();
            assert_eq!(exact[2],cf(&f(s)));assert_eq!(exact[3],cf(&f(v)));
        }
        assert_eq!(issue.score_joint(&observe(&d,[0.;2],[dl;2])).unwrap().relation,ShortOutside);
        assert_eq!(issue.score_joint(&observe(&d,[sl;2],[0.;2])).unwrap().relation,SecondOutside);
        assert_eq!(issue.score_joint(&observe(&d,[0.;2],[0.;2])).unwrap().relation,BothOutside);
    }
    #[test]
    fn both_raw_validation_bands_can_widen_yet_fail_jointly(){
        let d=design();let p=issue_held_standards(&train(3./8192.),&d,true).unwrap();
        assert_eq!(p.joint_vertices().len(),5);
        let e=1./1024.;let s=319./512.;let v=141./2048.;
        let mut h=observe(&d,[s-e,s+e],[v-e,v+e]);
        // Same difference width split across two actually raw voltage bands.
        h.second.single_terminal_v=[4.-e/2.,4.+e/2.];
        h.second.array_terminal_v=[4.+v-e/2.,4.+v+e/2.];
        assert_eq!(p.score_joint(&h).unwrap().relation,MarginalsOnly);
        let ok=observe(&d,[5./8.;2],[11./128.;2]); // r=1/8, k=1/2
        assert_eq!(p.score_joint(&ok).unwrap().relation,JointlyCompatible);
    }
    #[test]
    fn repeated_bias_reuses_one_local_voltage_and_checks_zero_controls(){
        let d=design();
        let a=raw(pair("a",1.,2,1.),[0.,10.],[9.;2]);
        let b=raw(pair("b",1.,3,1.),[0.,10.],[1.;2]);
        for v in [&a,&b]{assert_eq!(issue_held_standards(std::slice::from_ref(v),&d,true).unwrap().status,StandardsStatus::Issued);}
        // Both pairwise delta bands include zero, but H(3)>=H(2), which
        // forbids raw array terminals 1 then 9 in the reverse order.
        let joint=issue_held_standards(&[a,b],&d,true).unwrap();
        assert_eq!(joint.status,StandardsStatus::CalibrationIncompatible);
        assert_eq!(joint.score_joint(&observe(&d,[0.;2],[0.;2])).unwrap().relation,NoPrediction);
        let mut zero=raw(pair("z",1.,2,0.),[3.,4.],[4.,5.]);
        assert_eq!(issue_held_standards(&[zero.clone()],&d,true).unwrap().status,StandardsStatus::Hold);
        zero.single_terminal_v=[2.,3.];
        assert_eq!(issue_held_standards(&[zero.clone()],&d,true).unwrap().status,StandardsStatus::CalibrationIncompatible);
        zero.registration.qualified=false;
        assert_eq!(issue_held_standards(&[zero],&d,true).unwrap().status,StandardsStatus::Hold);
    }
    #[test]
    fn sign_endpoints_zero_and_nondyadic_bounds_use_exact_arithmetic(){
        let mut d=design();d.short.total_current_a=-2.;
        let c=raw(pair("neg",1.,2,-1.),[-2.;2],[-3.;2]); // r+7k=1
        let p=issue_held_standards(std::slice::from_ref(&c),&d,true).unwrap();
        // H(-2) ranges from -2 to -8/7, not its outward display.
        let upper=f(-8.).div(&f(7.));
        assert_eq!(p.marginal_endpoint_cf(Standard::MetalShort,true),Some(cf(&upper)));
        let n=upper.bracket()[1].unwrap();
        assert_eq!(p.score_joint(&observe(&d,[n;2],[-100.,100.])).unwrap().relation,ShortOutside);
        assert_eq!(p.score_joint(&observe(&d,[upper.bracket()[0].unwrap(),n],[-100.,100.])).unwrap().relation,JointlyCompatible);
        d.short.total_current_a=0.;
        d.second=pair("unseen",3.,7,0.);
        let p=issue_held_standards(&[c],&d,true).unwrap();
        assert_eq!(p.score_joint(&observe(&d,[0.;2],[0.;2])).unwrap().relation,JointlyCompatible);
        assert_eq!(p.score_joint(&observe(&d,[1.;2],[1.;2])).unwrap().relation,BothOutside);
        let one=raw(pair("one",1.,2,1.),[2.;2],[2.;2]);
        let p=issue_held_standards(&[one],&d,true).unwrap();
        assert_eq!(p.joint_vertices().len(),1);
        assert_eq!(p.joint_vertices()[0].lead,[[Some(0.);2];2]);
    }
    #[test]
    fn raw_voltage_cancellation_cannot_round_into_a_false_positive(){
        let d=design();let small=2f64.powi(-60);
        let c=raw(pair("tiny",1.,2,1.),[small;2],[1.;2]);
        let p=issue_held_standards(&[c],&d,true).unwrap();
        // Binary64 subtraction is 1, but exact H(1)<=1-2^-60.
        assert_eq!(1.-small,1.);
        assert_eq!(p.marginal_endpoint_cf(Standard::MetalShort,true),Some(cf(&f(1.).sub(&f(small)))));
        assert_eq!(p.score_joint(&observe(&d,[1.;2],[-100.,100.])).unwrap().relation,ShortOutside);
    }
    #[test]
    fn freeze_rejects_reused_standards_unmatched_actuals_and_wrong_acquisitions(){
        let d=design();let t=train(0.);
        let mut same_side=d.clone();same_side.second.side=1.;
        assert_eq!(issue_held_standards(&t,&same_side,true).unwrap().status,StandardsStatus::Hold);
        let mut mixed=t.clone();mixed[1].registration.side=1.5;
        assert_eq!(issue_held_standards(&mixed,&d,true).unwrap().status,StandardsStatus::Hold);
        let mut reused=t.clone();reused[1].registration.id=d.short.id.clone();
        assert!(issue_held_standards(&reused,&d,true).is_err());
        let mut off=d.clone();off.second=pair("new",2.,3,0.1);
        // Neither nearby binary64 0.3 is exactly 3 times binary64 0.1.
        assert_eq!(issue_held_standards(&t,&off,true).unwrap().status,StandardsStatus::Hold);
        let p=issue_held_standards(&t,&d,true).unwrap();
        let mut h=observe(&d,[0.,1.],[0.,1.]);h.second.registration.qualified=false;
        assert_eq!(p.score_joint(&h).unwrap().relation,NoPrediction);
        h.second.registration.qualified=true;h.short.total_current_a=f64::from_bits(1f64.to_bits()+1);
        assert!(p.score_joint(&h).is_err());h.short=d.short.clone();h.second.registration.side=7.;
        assert!(p.score_joint(&h).is_err());h.second.registration=d.second.clone();h.corrected_short_v=[1.,0.];
        assert!(p.score_joint(&h).is_err());h.corrected_short_v=[0.,1.];h.short.id="not-metal".into();
        assert!(p.score_joint(&h).is_err());
    }
    // Independent primal: raw terminal bands imply inequalities in (r,k)
    // by eliminating the one unrestricted local voltage for each pair. All
    // simulated j in this family differ. Every nonempty bounded feasible
    // set, including a point or segment, contains an intersection of two
    // nonparallel boundary lines. Test raw half-planes, not the shipped clipper.
    #[test]
    fn joint_delayed_scores_match_independent_two_line_vertex_enumeration(){
        type Row=[i64;3];
        fn feasible(rows:&[Row])->bool {
            for (i,[a,b,c]) in rows.iter().copied().enumerate(){
                for [d,e,f] in rows.iter().copied().skip(i+1){
                    let det=a*e-b*d;if det==0{continue;}
                    let (x,y)=(c*e-b*f,a*f-c*d);
                    if rows.iter().all(|[l,m,w]|(l*x+m*y-w*det)*det.signum()<=0){return true;}
                }
            }
            false
        }
        let mut d=design();d.short.total_current_a=2.;d.second=pair("hold",3.,2,1.);
        let mut counts=[0;3];
        for d1 in [3,7,11] { for d2 in [9,29,65] { for e in [0,3,10] {
            let c1=raw(pair("cal1",1.,2,1.),[0.;2],[d1 as f64,(d1+e) as f64]);
            let c2=raw(pair("cal2",1.,2,2.),[0.;2],[d2 as f64,(d2+e) as f64]);
            let p=issue_held_standards(&[c1,c2],&d,true).unwrap();
            let base=[[-1,0,0],[0,-1,0],[-1,-7,-d1],[1,7,d1+e],[-2,-56,-d2],[2,56,d2+e]];
            assert_eq!(p.status==StandardsStatus::Issued,feasible(&base));
            if p.status!=StandardsStatus::Issued {continue;}
            for s in [1,6,10,14,20,30,50] { for delta in [1,4,7,10,15,25] {
                let mut a=base.to_vec();a.extend([[-2,-8,-s],[2,8,s+3]]);
                let mut b=base.to_vec();b.extend([[-1,-7,-delta],[1,7,delta+2]]);
                let mut joint=a.clone();joint.extend_from_slice(&b[base.len()..]);
                let yes=feasible(&joint);let marg=feasible(&a)&&feasible(&b);
                let pred=p.score_joint(&observe(&d,[s as f64,(s+3) as f64],[delta as f64,(delta+2) as f64])).unwrap();
                assert_eq!(pred.relation==JointlyCompatible,yes);
                assert_eq!(pred.relation==MarginalsOnly,marg&&!yes);
                if yes {counts[0]+=1;} else if marg {counts[1]+=1;} else {counts[2]+=1;}
            } }
        } } }
        assert!(counts.iter().all(|&n|n>0));
    }
}
