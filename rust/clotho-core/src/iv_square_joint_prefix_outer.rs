//! Joint raw-prefix outer prediction for a finite curvature-contrast bank.
//!
//! Two earlier raw voltages p and q lie in closed hard bands. Every frozen
//! direction must use the SAME p, q and fixture coefficient k. Project the
//! resulting four-dimensional linear constraints onto the future raw voltage
//! v, without reading that voltage. An admissible tuple is a witness for this
//! finite relaxation, not proof of one common curvature trajectory. The two
//! endpoints can require different tuples. All arithmetic uses the exact
//! values of the finite binary64 inputs and rational contrast weights.

use super::{
    freeze_contrast_bank, project, BankScore, BankStatus, ContrastDirection,
    Cut, ExactBand, FrozenContrastBank, IssuedContrastBank, Point,
    RawContrastBand, RawContrastModel, R, f, n, neg, scaled, valid,
};
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::clip_closed;
use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeMap;

const MAX_DIRECTIONS: usize = 12;
type RawPoint = [R; 4]; // k, first known V, second known V, held V
fn zeros() -> RawPoint { std::array::from_fn(|_| n(0)) }

#[derive(Clone, Debug)]
struct Face { a: RawPoint, b: R, strict: bool } // a.x <= b (or < b)

fn slab(out: &mut Vec<Face>, a: RawPoint, b: ExactBand, included: [bool; 2]) {
    out.push(Face { a: std::array::from_fn(|i| neg(&a[i])), b: neg(&b[0]), strict: !included[0] });
    out.push(Face { a, b: b[1].clone(), strict: !included[1] });
}

// Retain the tightest parallel bound, including strictness on ties. A
// directionless contradiction stays as a face; a tautology can disappear.
fn tighten(rows: Vec<Face>) -> Vec<Face> {
    let mut map = BTreeMap::new();
    for mut r in rows {
        let Some(first) = r.a.iter().find(|v| v.sign() != Equal) else {
            if r.b.sign() == Less || (r.b.sign() == Equal && r.strict) { return vec![r]; }
            continue;
        };
        let s = if first.sign() == Less { neg(first) } else { first.clone() };
        r.a = r.a.map(|v| v.div(&s));
        r.b = r.b.div(&s);
        let old = map.entry(r.a).or_insert_with(|| (r.b.clone(), r.strict));
        if r.b < old.0 { *old = (r.b, r.strict); }
        else if r.b == old.0 { old.1 |= r.strict; }
    }
    map.into_iter().map(|(a,(b,strict))| Face { a, b, strict }).collect()
}

// Exact Fourier–Motzkin on a bounded coordinate. A lower and upper bound
// that just touch are allowed only if BOTH were weak. Singleton hard boxes
// are substituted directly instead of multiplying redundant faces.
fn remove(rows: &[Face], axis: usize, domain: &ExactBand) -> Vec<Face> {
    if domain[0] == domain[1] {
        return tighten(rows.iter().cloned().map(|mut r| {
            r.b = r.b.sub(&r.a[axis].mul(&domain[0]));
            r.a[axis] = n(0); r
        }).collect());
    }
    let (mut pos, mut minus, mut neutral) = (vec![],vec![],vec![]);
    for mut r in rows.iter().cloned() {
        let sign = r.a[axis].sign();
        if sign == Equal { neutral.push(r); continue; }
        let d = if sign == Less { neg(&r.a[axis]) } else { r.a[axis].clone() };
        r.a = r.a.map(|v| v.div(&d)); r.b = r.b.div(&d);
        if sign == Less { minus.push(r); } else { pos.push(r); }
    }
    for p in &pos { for m in &minus {
        neutral.push(Face { a: std::array::from_fn(|i| p.a[i].add(&m.a[i])),
            b: p.b.add(&m.b), strict: p.strict || m.strict });
    }}
    tighten(neutral)
}

// At fixed other coordinates recover one admissible raw reading. Computing
// the midpoint of a genuine interval avoids all strict boundary faces.
fn recover(rows: &[Face], axis: usize, x: &RawPoint, domain: &ExactBand) -> Option<R> {
    let mut span = domain.clone();
    let mut closed = [true; 2];
    for r in rows {
        let mut slack = r.b.clone();
        for (j, v) in x.iter().enumerate() {
            if j != axis { slack = slack.sub(&r.a[j].mul(v)); }
        }
        let side = match r.a[axis].sign() {
            Less => 0, Greater => 1, Equal => {
                if slack.sign() == Less || (slack.sign() == Equal && r.strict) { return None; }
                continue;
            }
        };
        let b = slack.div(&r.a[axis]);
        if (side == 0 && b > span[0]) || (side == 1 && b < span[1]) {
            span[side] = b; closed[side] = !r.strict;
        } else if b == span[side] { closed[side] &= !r.strict; }
    }
    if span[1] < span[0] || (span[0] == span[1] && closed != [true;2]) { None }
    else { Some(span[0].add(&span[1]).div(&n(2))) }
}

/// Freeze before either prefix or future target raw voltage is supplied.
/// 1..=12 signed directions. This is a bounded four-dimensional solver, not
/// the 64-direction two-dimensional baseline with independent prefix errors.
pub fn freeze_joint_prefix(
    model: &RawContrastModel, achieved_current_a: [f64;3], target: usize,
    directions: &[ContrastDirection],
) -> Result<FrozenJointPrefix,String> {
    if directions.len() > MAX_DIRECTIONS { return Err("joint prefix requires at most twelve prespecified directions".into()); }
    Ok(FrozenJointPrefix { bank: freeze_contrast_bank(model,achieved_current_a,target,directions)? })
}

#[derive(Clone,Debug)]
pub struct FrozenJointPrefix { bank: FrozenContrastBank }
#[derive(Clone,Debug)]
struct Projection {
    original: Vec<Face>, first_removed: Vec<Face>, first: usize,
    known: [ExactBand;2], hull: Vec<Point>, cuts: Vec<Cut>, voltage: RawContrastBand,
}
#[derive(Clone,Debug)]
pub struct IssuedJointPrefix { comparison: IssuedContrastBank, lifted: Option<Projection> }

impl FrozenJointPrefix {
    /// Supply exactly the two already-observed raw voltage bands, in
    /// registration order with the future target omitted.
    pub fn issue(&self, known_raw_v: [[f64;2];2]) -> Result<IssuedJointPrefix,String> {
        let comparison = self.bank.issue(known_raw_v)?;
        if comparison.status() != BankStatus::ConditionalOuter {
            return Ok(IssuedJointPrefix {comparison, lifted: None});
        }
        let [p,q] = known_raw_v.map(|b| b.map(f));
        let known = [p,q];
        let h = self.bank.held;
        let prefix: Vec<_> = (0..3).filter(|&i|i != h).collect();
        let mut original = Vec::new();
        for (i, range) in known.iter().enumerate() {
            let mut unit = zeros(); unit[i+1] = n(1);
            slab(&mut original, unit, range.clone(), [true;2]);
        }
        for dir in &self.bank.directions {
            let d = dir.data.as_ref().ok_or("issued direction missing its frozen kernel")?;
            // Single-contrast bounds include its k projection. Remove it
            // before retaining k explicitly. Raw anchors give chord_sum.
            let kc = scaled(&d.cubic,&d.fixture_k);
            let b = std::array::from_fn(|i| d.support.exact[i].sub(&kc[i]).add(&d.chord_sum));
            slab(&mut original,[neg(&d.cubic),d.weights[prefix[0]].clone(),
                d.weights[prefix[1]].clone(),d.weights[h].clone()],b,d.support.closed);
        }
        let original = tighten(original);
        // Eliminate a pinned coordinate first, otherwise the one whose
        // lower/upper cross product is smaller. Initial <=28 faces; for
        // twelve directions the first cross product has <=13*13 terms.
        let complexity = |axis:usize| {
            if known[axis-1][0] == known[axis-1][1] {return 0;}
            original.iter().filter(|r|r.a[axis].sign()==Less).count()
                *original.iter().filter(|r|r.a[axis].sign()==Greater).count()
        };
        let first = if complexity(1) <= complexity(2) {1} else {2};
        let second = 3-first;
        let first_removed = remove(&original, first, &known[first-1]);
        let projection = remove(&first_removed, second, &known[second-1]);
        let mut hull = comparison.hull.clone();
        let mut cuts = comparison.cuts.clone();
        for r in projection {
            debug_assert!(r.a[1].sign()==Equal && r.a[2].sign()==Equal);
            let cut = Cut{a:r.a[0].clone(), b:r.a[3].clone(), c:r.b, strict:r.strict};
            hull = clip_closed(&hull,&cut.a,&cut.b,&cut.c);
            cuts.push(cut);
            if hull.is_empty() { break; }
        }
        let lifted = project(&hull,&cuts,1).map(|voltage| Projection {
            original,first_removed,first,known,hull,cuts,voltage,
        });
        Ok(IssuedJointPrefix{comparison,lifted})
    }
}

#[derive(Clone,Debug)]
pub struct PrefixWitness { point: RawPoint }
impl PrefixWitness {
    /// Ordered [fixture k, first and second known raw V, target raw V].
    /// The tuple satisfies all finite directions with the same two prefix
    /// coordinates, not necessarily one local curvature function for all.
    pub fn exact_cf(&self) -> [(bool,Vec<String>);4] { std::array::from_fn(|i|cf(&self.point[i])) }
    pub fn displays(&self) -> [[Option<f64>;2];4] { std::array::from_fn(|i|self.point[i].bracket()) }
}

impl IssuedJointPrefix {
    pub fn status(&self) -> BankStatus {
        if self.lifted.is_some() { BankStatus::ConditionalOuter }
        else if self.comparison.status()==BankStatus::Hold { BankStatus::Hold }
        else {BankStatus::PrefixExcluded}
    }
    pub fn hold_reason(&self) -> Option<&'static str> { self.comparison.hold_reason() }
    pub fn held_voltage_outer(&self) -> Option<&RawContrastBand> { self.lifted.as_ref().map(|p|&p.voltage) }
    /// Same raw information, same directions and one shared k, but each row
    /// separately selects its p,q inside the two measured hard bands.
    pub fn separate_prefix_comparator(&self) -> &IssuedContrastBank { &self.comparison }

    pub fn score_closed(&self, observed_v:[f64;2]) -> Result<BankScore,String> {
        if !valid(observed_v) {return Err("finite ordered held voltage band required".into());}
        Ok(match self.status() {
            BankStatus::Hold=>BankScore::Hold, BankStatus::PrefixExcluded=>BankScore::PrefixExcluded,
            BankStatus::ConditionalOuter=>if self.lifted.as_ref().expect("issued").voltage.intersects(&observed_v.map(f)) {
                BankScore::NotExcluded
            } else {BankScore::Excluded},
        })
    }
    /// After release: sharp k projection FOR THE FINITE RELAXATION, after
    /// restricting the future raw voltage to the supplied closed band.
    pub fn consistent_k_outer(&self, observed_v:[f64;2])->Result<Option<RawContrastBand>,String> {
        if !valid(observed_v) {return Err("finite ordered held voltage band required".into());}
        let Some(p)=&self.lifted else {return Ok(None)};
        let [lo,hi]=observed_v.map(f);
        let a=clip_closed(&p.hull,&n(0),&n(-1),&neg(&lo));
        Ok(project(&clip_closed(&a,&n(0),&n(1),&hi),&p.cuts,0))
    }
    /// One exact shared tuple for a delayed point, not a calibrated fit.
    pub fn witness_for_voltage(&self, raw_v:f64)->Result<Option<PrefixWitness>,String>{
        if !raw_v.is_finite(){return Err("finite held raw voltage required".into());}
        let Some(k) = self.consistent_k_outer([raw_v;2])? else {return Ok(None)};
        let p=self.lifted.as_ref().expect("feasible slice only after issue");
        let mut x=zeros();
        x[0]=k.exact[0].add(&k.exact[1]).div(&n(2));
        x[3]=f(raw_v);
        let second=3-p.first;
        x[second]=recover(&p.first_removed,second,&x,&p.known[second-1])
            .ok_or("joint-prefix projected witness lost second coordinate")?;
        x[p.first]=recover(&p.original,p.first,&x,&p.known[p.first-1])
            .ok_or("joint-prefix projected witness lost first coordinate")?;
        Ok(Some(PrefixWitness{point:x}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{LeadCoupon,LeadCouponKind};
    use crate::iv_square_raw_curvature_contrast::CurvatureRegularity::{ContinuousSecondDerivative,LipschitzFirstDerivative};

    fn q(a:i64,b:i64)->R {n(a).div(&n(b))}
    fn model()->RawContrastModel{
        RawContrastModel {
            anchors_iv:[[0.,0.],[2.,0.]], source_side:1.,training_side:1.,
            training_controls:vec![LeadCoupon{id:"paired".into(),
                kind:LeadCouponKind::Parallel{copies:2,side:1.},current_a:[0.5;2],
                voltage_v:[0.,0.5],qualified:true}],r_prior_ohm:[0.,1.],
            k_prior_v_per_a3:[0.,1.],fixture_aperture_a:[-3.,3.],curvature_v_per_a2:[0.,0.],
            regularity:LipschitzFirstDerivative,same_state_plane_and_currents_qualified:true,
            curvature_and_aperture_qualified:true,full_independent_family:true,
        }
    }
    const X:[f64;3]=[0.5,1.,1.5];
    fn ints(w:[i32;3])->ContrastDirection{w.map(|a|(a,1))}
    fn seven(h:usize)->Vec<ContrastDirection>{
        let others:Vec<_>=(0..3).filter(|&i|i!=h).collect();
        [(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,-1),(-1,1)].into_iter()
            .map(|(a,b)|{let mut w=[0;3];w[h]=1;w[others[0]]=a;w[others[1]]=b;ints(w)}).collect()
    }
    fn span(p:&IssuedJointPrefix)->ExactBand {p.held_voltage_outer().unwrap().exact.clone()}
    #[test]
    fn one_real_raw_prefix_not_one_per_comparison(){
        let mut m=model();m.k_prior_v_per_a3=[0.;2];
        let dirs=[ints([1,1,1]),ints([2,1,1])];
        let fr=freeze_joint_prefix(&m,X,1,&dirs).unwrap();
        let p=fr.issue([[0.,1.],[0.,0.]]).unwrap();
        assert_eq!(p.separate_prefix_comparator().held_voltage_outer().unwrap().exact,[n(-1),n(0)]);
        assert_eq!(span(&p),[n(0),n(0)]);
        assert_eq!(p.score_closed([-0.5;2]),Ok(BankScore::Excluded));
        assert!(p.witness_for_voltage(-0.5).unwrap().is_none());
        let w=p.witness_for_voltage(0.).unwrap().unwrap();
        assert_eq!(w.point,[n(0),n(0),n(0),n(0)]);
        // Unequal target sign, repeated directions and relative-order reversal do not change the set.
        let other=freeze_joint_prefix(&m,X,1,&[ints([-2,-1,-1]),dirs[0],dirs[0]]).unwrap()
            .issue([[0.,1.],[0.,0.]]).unwrap();
        assert_eq!(span(&p),span(&other));
        let impossible=fr.issue([[0.25,1.],[0.;2]]).unwrap();
        assert_eq!(impossible.status(),BankStatus::PrefixExcluded);
        assert_eq!(impossible.score_closed([0.;2]),Ok(BankScore::PrefixExcluded));
        assert_eq!(impossible.separate_prefix_comparator().status(),BankStatus::ConditionalOuter);
    }
    #[test]
    fn independent_raw_optimum_on_asymmetric_bounded_two_prefixes(){
        // Directly forward-integrated planted X''=(-2,3,-2,3)/16 with
        // 1/2-wide pieces; r=1/8, k=1/16; X(-2)=1, X'(-2)=3.
        let mut m=model();m.anchors_iv=[[-2.,0.25],[0.,447./64.]];
        m.curvature_v_per_a2=[-1./8.,3./16.];
        let d=seven(2);let bank=freeze_joint_prefix(&m,[-1.5,-1.,-0.5],2,&d).unwrap();
        let p=bank.issue([[266./128.,268./128.],[484./128.,486./128.]]).unwrap();
        let old=&p.separate_prefix_comparator().held_voltage_outer().unwrap().exact;
        // Each endpoint independently certified from the original linear rows.
        assert_eq!(*old,[q(14407,2688),q(14657,2688)]);
        assert_eq!(span(&p),[q(8239,1536),q(8369,1536)]);
        assert_eq!(p.score_closed([5.36;2]),Ok(BankScore::Excluded));
        assert_eq!(p.separate_prefix_comparator().score_closed([5.36;2]),Ok(BankScore::NotExcluded));
        assert!(p.witness_for_voltage(173./32.).unwrap().is_some());
        assert_eq!(p.held_voltage_outer().unwrap().included(),[true,true]);
    }
    #[test]
    fn strict_open_faces_are_not_turned_into_attainable_points(){
        let w=[[(-4,3),(2,1),(-4,3)]];
        for (regularity,expected) in [(LipschitzFirstDerivative,true),(ContinuousSecondDerivative,false)] {
            let mut m=model();m.anchors_iv=[[0.,3.],[2.,0.]];
            m.curvature_v_per_a2=[-9./32.,9./32.]; m.regularity=regularity;
            let p=freeze_joint_prefix(&m,X,1,&w).unwrap().issue([[459./256.;2],[27./256.;2]]).unwrap();
            assert_eq!(span(&p)[0],q(47,64));
            assert_eq!(p.held_voltage_outer().unwrap().included(),[expected,expected]);
            assert_eq!(p.consistent_k_outer([47./64.;2]).unwrap().is_some(),expected);
            assert_eq!(p.witness_for_voltage(47./64.).unwrap().is_some(),expected);
            assert!(p.witness_for_voltage(0.7625).unwrap().is_some());
        }
        // Strict p>V and p<=V lose p and give the pure, infeasible 0<0.
        let a=[n(0),n(1),n(0),n(-1)];
        let rows=vec![Face{a:a.clone(),b:n(0),strict:false},Face{a:a.map(|x|neg(&x)),b:n(0),strict:true}];
        let terminal=remove(&rows,1,&[n(-2),n(2)]);
        assert_eq!(terminal.len(),1);
        assert_eq!(terminal[0].a,zeros());assert!(terminal[0].strict && terminal[0].b==n(0));
    }
    #[test]
    fn finite_relaxation_witness_is_not_a_common_physical_curve(){
        let mut m=model();m.k_prior_v_per_a3=[0.;2];
        // Flat X and zero anchors physically give only zero. The weak bank
        // cannot see that a known voltage of one contradicts that entire law.
        let p=freeze_joint_prefix(&m,X,1,&[ints([0,1,0])]).unwrap().issue([[1.;2],[2.;2]]).unwrap();
        let w=p.witness_for_voltage(0.).unwrap().unwrap();
        assert_eq!(w.point,[n(0),n(1),n(2),n(0)]);
        assert_eq!(p.score_closed([0.,0.]),Ok(BankScore::NotExcluded));
    }
    #[test]
    fn independent_forward_curves_keep_planted_joint_values_at_each_held_slot(){
        let mut m=model();m.curvature_v_per_a2=[-1./8.,3./16.];
        for a in [-2.0f64,0.] { for k in [0.,0.125,0.5] { for mask in [0u8,3,6,11,15] {
            // Deliberately generate all raw ordinates from twice-integrated X,
            // independent of the contrast-kernel and FM implementation.
            let raw=|i:f64| {
                let t=i-a;
                let integ:f64=(0..4).map(|z| {
                    let u=if mask&(1<<z)==0{-1./8.}else{3./16.};
                    let left=(t-z as f64/2.).max(0.);let right=(t-(z+1) as f64/2.).max(0.);
                    u*(left*left-right*right)/2.
                }).sum();
                1.+3.*t+integ+i/8.+k*i*i*i
            };
            let x=[a+0.25,a+0.75,a+1.375];let y=x.map(raw);
            m.anchors_iv=[[a,raw(a)],[a+2.,raw(a+2.)]];
            for held in 0..3 {
                let ids:Vec<_>=(0..3).filter(|&i|i!=held).collect();
                let fr=freeze_joint_prefix(&m,x,held,&seven(held)).unwrap();
                for e in [0.,1./128.] {
                    let b=std::array::from_fn(|j|[y[ids[j]]-e,y[ids[j]]+e]);
                    let issued=fr.issue(b).unwrap(); let target=y[held];
                    let band=issued.consistent_k_outer([target;2]).unwrap().unwrap();
                    assert!(band.intersects(&[f(k),f(k)]));
                    let witness=issued.witness_for_voltage(target).unwrap().unwrap();
                    assert_eq!(witness.point[3],f(target));
                    let l=issued.lifted.as_ref().unwrap();
                    for cut in &l.original {
                        let d=(0..4).fold(n(0),|s,j|s.add(&cut.a[j].mul(&witness.point[j])));
                        assert!(d<cut.b||(!cut.strict&&d==cut.b));
                    }
                    let v=span(&issued);
                    let o=&issued.separate_prefix_comparator().held_voltage_outer().unwrap().exact;
                    assert!(o[0]<=v[0] && v[1]<=o[1]);
                    if e==0. {assert_eq!(*o,v);}
                }
            }
        }}}
    }
    #[test]
    fn missing_qualifications_are_not_exclusions(){
        let mut m=model();m.curvature_and_aperture_qualified=false;
        let fr=freeze_joint_prefix(&m,X,1,&seven(1)).unwrap();
        let h=fr.issue([[0.,1.],[1.,2.]]).unwrap();
        assert_eq!(h.status(),BankStatus::Hold);assert!(h.hold_reason().is_some());
        assert_eq!(h.score_closed([2.;2]),Ok(BankScore::Hold));
        assert!(h.consistent_k_outer([2.,2.]).unwrap().is_none());
        assert!(h.score_closed([f64::NAN,2.]).is_err());
        assert!(fr.issue([[3.,2.],[1.;2]]).is_err());
        assert!(freeze_joint_prefix(&m,X,1,&[ints([1,1,1]);13]).is_err());
    }
}

#[path = "iv_square_c2_mesh_inner.rs"]
pub mod c2_mesh;
