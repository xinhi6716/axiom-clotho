//! Freeze channel-specific raw uncertainty allowances *before* the held readings.
//!
//! Raw channels are [training single, training array, second single, second array,
//! corrected same-route SHORT]. Each has nonnegative [lower,upper] additions, in
//! volts per unit of a common dimensionless scale z. Its original closed band
//! [l,h] becomes [l - z*w_lower, h + z*w_upper]. A zero allowance keeps that
//! side of the original raw interval EXACTLY fixed, including at arbitrarily
//! large z. Set the first two pairs of allowances to zero to keep the training
//! observations untouched. Nothing here replaces the original held verdict.
//!
//! Two sizes may have entirely different local voltages. Eliminating each from
//! its pair makes the lower contrast allowance array_lower + single_upper;
//! upper is array_upper + single_lower. Do not assign these to the wrong sign
//! or inflate derived contrasts as if they were two raw meters. The two
//! contrasts and SHORT still share the same nonnegative r and k.
//!
//! A finite minimum has an attaining raw witness and nonnegative dual proof.
//! If *no* finite scale suffices, a Farkas certificate on immutable faces
//! proves 0 <= -1. An unusable original prediction is neither outcome. These
//! are deterministic, Cartesian raw hard intervals with no signed correlation
//! assumed. The reported scale is not a probability, fault attribution, or
//! permission to use the widened data for training. The API separates issue
//! from observation; it cannot establish chronology or hardware provenance.

use super::{
    cf, contrast, f, faces, n, neg, solve, value, Face, JointStandardsRelation,
    JointStandardsScore, ParallelCalibration, Rat, RawJointBracket, RawJointExact,
    RawJointForecast, HeldStandardsObserved, Q3,
};

/// An issued forecast and one raw error model selected without any held voltage.
#[derive(Clone, Debug)]
pub struct FrozenRawBudget {
    forecast: RawJointForecast,
    rates: [[Rat; 2]; 5],
}

impl RawJointForecast {
    /// Register [downward,upward] hard allowances on the FIVE ORIGINAL raw
    /// bands. Their order is training single, training array, held single,
    /// held array, corrected SHORT. All rates may be zero.
    pub fn with_raw_budget(&self, raw_rates_v: [[f64; 2]; 5]) -> Result<FrozenRawBudget,String> {
        if raw_rates_v.iter().flatten().any(|v| !v.is_finite() || *v < 0.) {
            return Err("all five raw lower/upper allowances must be finite and nonnegative".into());
        }
        Ok(FrozenRawBudget{forecast:self.clone(),rates:raw_rates_v.map(|x| x.map(f))})
    }
}

/// The relation on the unmodified frozen packet stays visible in every case.
#[derive(Clone, Debug)]
pub struct WeightedRawScore {
    pub original: JointStandardsScore,
    pub budget: BudgetOutcome,
}

#[derive(Clone, Debug)]
pub enum BudgetOutcome {
    /// Original forecast/acquisition was not qualified; never call this a rejection.
    NoPrediction,
    /// Contains an attainable minimum, including zero if already jointly compatible.
    Minimum(BudgetMinimum),
    /// No finite scale along these preregistered allowances suffices.
    ImpossibleUnderLocks(LockedContradiction),
}

impl BudgetOutcome {
    /// Closed test. None for NoPrediction, false for every finite limit in the
    /// presence of an immutable contradiction. No binary64 endpoint rounding.
    pub fn fits_scale(&self, scale:f64) -> Result<Option<bool>,String> {
        if !scale.is_finite() || scale<0. {return Err("budget scale must be finite and nonnegative".into());}
        Ok(match self {
            Self::NoPrediction=>None,
            Self::Minimum(m)=>Some(m.scale<=f(scale)),
            Self::ImpossibleUnderLocks(_)=>Some(false),
        })
    }
}

#[derive(Clone, Debug)]
pub struct BudgetMinimum {
    scale: Rat,
    point: [Rat;9],
    shift: [Rat;5],
    dual: [Rat;9],
}

fn original_dual(l:&[Rat;9])->[RawJointExact;13]{
    // A lower contrast face is the sum of the lower array and upper single
    // faces, with no other rescaling. This cancels the independently unknown
    // local voltage. The inverse incidence gives an original-space certificate.
    [1,0,0,1, 3,2,2,3, 4,5, 6,7,8].map(|i|cf(&l[i]))
}

impl BudgetMinimum {
    /// Signed continued fractions with binary integer strings (not decimal coefficients).
    pub fn scale_cf(&self)->RawJointExact{cf(&self.scale)}
    pub fn scale_bracket(&self)->RawJointBracket{self.scale.bracket()}
    /// [r,k,training local,held local,training single,training array,held single,held array,SHORT].
    pub fn witness_cf(&self)->[RawJointExact;9]{std::array::from_fn(|i|cf(&self.point[i]))}
    /// Signed distance of each attained raw witness voltage from its original
    /// closed interval: negative below, positive above, zero already inside.
    pub fn raw_displacement_cf(&self)->[RawJointExact;5]{std::array::from_fn(|i|cf(&self.shift[i]))}
    /// Nonnegative multipliers for 13 original inequalities in order:
    /// five pairs of [lower,upper] raw bands, then r>=0, k>=0, scale>=0.
    /// In coordinates (r,k,local_train,local_held,z), each row is A_i x<=b_i.
    /// The returned row combination has lambda A=[0,0,0,0,-1] and
    /// -lambda b=min z. Together with the witness this proves sharpness.
    pub fn raw_dual_cf(&self)->[RawJointExact;13]{original_dual(&self.dual)}
}

#[derive(Clone, Debug)]
pub struct LockedContradiction { dual:[Rat;9] }
impl LockedContradiction {
    /// Same 13 raw inequalities/order as BudgetMinimum::raw_dual_cf. Only
    /// immutable raw band sides and nonnegativity of r,k can have nonzero
    /// coefficients. The nonnegative combination has lambda A=0, lambda b=-1.
    pub fn raw_farkas_cf(&self)->[RawJointExact;13]{original_dual(&self.dual)}
}

impl FrozenRawBudget {
    pub fn score(&self,held:&HeldStandardsObserved)->Result<WeightedRawScore,String>{
        let original=self.forecast.standards.score_joint(held)?;
        if original.relation==JointStandardsRelation::NoPrediction {
            return Ok(WeightedRawScore{original,budget:BudgetOutcome::NoPrediction});
        }
        let rows=self.forecast.rows.as_ref().ok_or("missing issued raw design")?;
        let t=&self.forecast.training;
        let spans=[contrast(t),contrast(&held.second),held.corrected_short_v.map(f)];
        let mut fs=faces(rows,&spans);
        let w=&self.rates;
        for (j,row) in [w[1][0].add(&w[0][1]),w[1][1].add(&w[0][0]),
                         w[3][0].add(&w[2][1]),w[3][1].add(&w[2][0]),
                         w[4][0].clone(),w[4][1].clone()].into_iter().enumerate() {
            fs[j].a[2]=neg(&row);
        }
        let budget=match solve(&fs){
            None=>{
                if original.relation==JointStandardsRelation::JointlyCompatible {
                    return Err("an already compatible packet cannot have immutable contradictions".into());
                }
                let dual=locked_certificate(&fs).ok_or("could certify neither a minimum nor an immutable contradiction")?;
                BudgetOutcome::ImpossibleUnderLocks(LockedContradiction{dual})
            },
            Some(([r,k,scale],dual))=>{
                if (scale==n(0))!=(original.relation==JointStandardsRelation::JointlyCompatible) {
                    return Err("weighted zero-distance and original frozen verdict disagree".into());
                }
                let [u,ts,ta]=local_witness(t,&r,&k,&scale,&w[0],&w[1])?;
                let [v,hs,ha]=local_witness(&held.second,&r,&k,&scale,&w[2],&w[3])?;
                let short=value(held.short.total_current_a,&r,&k);
                let vals=[&ts,&ta,&hs,&ha,&short];
                let b=[t.single_terminal_v,t.array_terminal_v,held.second.single_terminal_v,
                       held.second.array_terminal_v,held.corrected_short_v];
                let shift:[Rat;5]=std::array::from_fn(|i|{
                    let [lo,hi]=b[i].map(f);
                    if vals[i]<&lo {vals[i].sub(&lo)}else if vals[i]>&hi {vals[i].sub(&hi)}else{n(0)}
                });
                if (0..5).any(|i|shift[i]<neg(&scale.mul(&w[i][0])) || shift[i]>scale.mul(&w[i][1])) {
                    return Err("reported raw witness exceeds its directional allowance".into());
                }
                BudgetOutcome::Minimum(BudgetMinimum{scale,point:[r,k,u,v,ts,ta,hs,ha,short],shift,dual})
            }
        };
        Ok(WeightedRawScore{original,budget})
    }
}

fn local_witness(c:&ParallelCalibration,r:&Rat,k:&Rat,z:&Rat,sw:&[Rat;2],aw:&[Rat;2])->Result<Q3,String>{
    let a=value(c.registration.single_current_a,r,k);
    let b=value(c.registration.array_total_a,r,k);
    let lo=f(c.single_terminal_v[0]).sub(&z.mul(&sw[0])).sub(&a)
        .max(f(c.array_terminal_v[0]).sub(&z.mul(&aw[0])).sub(&b));
    let hi=f(c.single_terminal_v[1]).add(&z.mul(&sw[1])).sub(&a)
        .min(f(c.array_terminal_v[1]).add(&z.mul(&aw[1])).sub(&b));
    if hi<lo {return Err("one common local voltage does not realize this pair".into())}
    Ok([lo.clone(),lo.add(&a),lo.add(&b)])
}

#[derive(Clone)]
struct WitnessRow {a:[Rat;2], b:Rat, weights:[Rat;9]}

/// Only immutable constraints can prevent feasibility at *all* finite z:
/// after they admit finite (r,k), large enough z satisfies every soft face.
/// Fourier-Motzkin on the 2-variable immutable subsystem carries a certificate
/// through its nonnegative row combinations; normalize 0<=b<0 to 0<=-1.
fn locked_certificate(fs:&[Face;9])->Option<[Rat;9]>{
    let mut a:Vec<_>=fs.iter().enumerate().filter(|(_,u)|u.a[2]==n(0)).map(|(i,u)|
        WitnessRow{a:[u.a[0].clone(),u.a[1].clone()],b:u.b.clone(),
                   weights:std::array::from_fn(|j|n(i64::from(i==j)))}
    ).collect();
    for axis in 0..2 {
        let mut next:Vec<_>=a.iter().filter(|u|u.a[axis]==n(0)).cloned().collect();
        for p in a.iter().filter(|u|u.a[axis]>n(0)){
            for m in a.iter().filter(|u|u.a[axis]<n(0)){
                let x=neg(&m.a[axis]);let y=&p.a[axis];
                let mix=|l:&Rat,r:&Rat|l.mul(&x).add(&r.mul(y));
                next.push(WitnessRow{a:std::array::from_fn(|j|mix(&p.a[j],&m.a[j])),
                    b:mix(&p.b,&m.b),weights:std::array::from_fn(|j|mix(&p.weights[j],&m.weights[j]))});
            }
        }
        a=next;
    }
    let bad=a.iter().find(|u|u.b<n(0))?;
    Some(std::array::from_fn(|j|bad.weights[j].div(&neg(&bad.b))))
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::iv_square_held_standards_joint::{HeldStandardsDesign,ParallelRegistration,ShortRegistration};
    use crate::iv_multiplicity_held_raw_joint::issue_raw_joint;

    fn reg(id:&str,side:f64,m:u32,j:f64)->ParallelRegistration{
        ParallelRegistration{id:id.into(),side,copies:m,single_current_a:j,array_total_a:(m as f64)*j,qualified:true}
    }
    fn raw(registration:ParallelRegistration, s:[f64;2],a:[f64;2])->ParallelCalibration{
        ParallelCalibration{registration,single_terminal_v:s,array_terminal_v:a}
    }
    fn foil()->(ParallelCalibration,HeldStandardsDesign,HeldStandardsObserved){
        let t=raw(reg("train",1.,2,1.),[10.;2],[14.;2]);
        let d=HeldStandardsDesign{short:ShortRegistration{id:"short".into(),total_current_a:1.,qualified:true},
                                  second:reg("test",2.,2,0.5)};
        let obs=HeldStandardsObserved{short:d.short.clone(),corrected_short_v:[23./8.;2],
                         second:raw(d.second.clone(),[4.;2],[4.+107./64.;2])};
        (t,d,obs)
    }
    fn q(a:i64,b:i64)->Rat{n(a).div(&n(b))}
    fn decode(x:&RawJointExact)->Rat{
        let integer=|bits:&str|bits.bytes().fold(n(0),|v,d|{
            assert!(matches!(d,b'0'|b'1'));v.mul(&n(2)).add(&n(i64::from(d-b'0')))
        });
        let mut parts=x.1.iter().rev();let mut v=integer(parts.next().unwrap());
        for part in parts{v=integer(part).add(&n(1).div(&v));}
        if x.0{neg(&v)}else{v}
    }
    #[derive(Clone)]
    struct RawFace{a:[Rat;5],b:Rat}
    // Original inequalities expressed WITHOUT eliminating either of the two
    // free local voltages. Lower before upper. Unknowns = r,k,u_train,u_held,z.
    fn instrument(t:&ParallelCalibration,h:&HeldStandardsObserved,w:[[f64;2];5])->Vec<RawFace>{
        let currents=[t.registration.single_current_a,t.registration.array_total_a,h.second.registration.single_current_a,
                      h.second.registration.array_total_a,h.short.total_current_a];
        let bands=[t.single_terminal_v,t.array_terminal_v,h.second.single_terminal_v,h.second.array_terminal_v,h.corrected_short_v];
        let mut fs=Vec::new();
        for i in 0..5{
            let x=f(currents[i]);let cube=x.mul(&x).mul(&x);
            for s in 0..2{
                let sign=if s==0 {n(-1)}else{n(1)};
                fs.push(RawFace{a:[x.mul(&sign),cube.mul(&sign),if i<2{sign.clone()}else{n(0)},
                                   if i==2||i==3{sign.clone()}else{n(0)},neg(&f(w[i][s]))],b:f(bands[i][s]).mul(&sign)});
            }
        }
        for axis in [0,1,4]{fs.push(RawFace{a:std::array::from_fn(|i|if i==axis{n(-1)}else{n(0)}),b:n(0)});}
        fs
    }
    fn check(fs:&[RawFace],out:&BudgetOutcome){
        let (lam,z,impossible)=match out{
            BudgetOutcome::NoPrediction=>panic!("qualified oracle expected"),
            BudgetOutcome::Minimum(m)=>{
                let p=m.witness_cf().map(|v|decode(&v));
                let z=decode(&m.scale_cf());let x=[p[0].clone(),p[1].clone(),p[2].clone(),p[3].clone(),z.clone()];
                for face in fs {
                    let a=(0..5).fold(n(0),|v,j|v.add(&face.a[j].mul(&x[j])));
                    assert!(a<=face.b);
                }
                for i in 0..5{
                    let a=(0..4).fold(n(0),|v,j|v.add(&fs[2*i+1].a[j].mul(&x[j])));
                    assert_eq!(a,p[4+i]);
                    let lo=neg(&fs[i*2].b);let hi=&fs[i*2+1].b;
                    let signed=if a<lo{a.sub(&lo)}else if a>*hi{a.sub(hi)}else{n(0)};
                    assert_eq!(signed,decode(&m.raw_displacement_cf()[i]));
                }
                (m.raw_dual_cf(),z,false)
            }
            BudgetOutcome::ImpossibleUnderLocks(v)=>(v.raw_farkas_cf(),n(1),true),
        };
        let l=lam.map(|v|decode(&v));
        assert!(l.iter().all(|v|*v>=n(0)));
        for j in 0..5{
            let total=(0..13).fold(n(0),|v,i|v.add(&fs[i].a[j].mul(&l[i])));
            assert_eq!(total,if j==4&&!impossible{n(-1)}else{n(0)});
        }
        assert_eq!((0..13).fold(n(0),|v,i|v.add(&fs[i].b.mul(&l[i]))),neg(&z));
        if impossible{
            for (face,weight) in fs.iter().zip(l){assert!(weight==n(0)||face.a[4]==n(0));}
        }
    }
    fn minimum(out:&BudgetOutcome)->&BudgetMinimum{
        match out{BudgetOutcome::Minimum(m)=>m,_=>panic!("expected finite raw budget")}
    }
    #[test]
    fn frozen_training_and_one_channel_budgets_have_different_exact_costs(){
        let (t,d,h)=foil();let p=issue_raw_joint(&t,&d,true).unwrap();
        let allowed=[[1.;2];5];
        let a=p.with_raw_budget(allowed).unwrap().score(&h).unwrap();
        assert_eq!(a.original.relation,JointStandardsRelation::MarginalsOnly);
        assert_eq!(minimum(&a.budget).scale,q(21,328));
        assert_eq!(minimum(&a.budget).scale_cf(),p.score_raw(&h).unwrap().repair.unwrap().epsilon_cf());
        check(&instrument(&t,&h,allowed),&a.budget);
        let mut locked=allowed;locked[0]=[0.;2];locked[1]=[0.;2];
        let s=p.with_raw_budget(locked).unwrap().score(&h).unwrap();
        let b=minimum(&s.budget);
        assert_eq!(b.scale,q(7,104));
        assert_eq!(b.witness_cf()[4],cf(&n(10)));
        assert_eq!(b.witness_cf()[5],cf(&n(14)));
        assert_eq!(s.budget.fits_scale(b.scale_bracket()[0].unwrap()),Ok(Some(false)));
        assert_eq!(s.budget.fits_scale(b.scale_bracket()[1].unwrap()),Ok(Some(true)));
        check(&instrument(&t,&h,locked),&s.budget);
        for (i,expect) in [q(21,8),q(21,8),q(21,128),q(21,128),q(3,8)].iter().enumerate(){
            let mut w=[[0.;2];5];w[i]=[1.;2];
            let s=p.with_raw_budget(w).unwrap().score(&h).unwrap();
            assert_eq!(minimum(&s.budget).scale,*expect);
            check(&instrument(&t,&h,w),&s.budget);
        }
    }
    #[test]
    fn all_directional_lock_patterns_match_sharp_raw_relation_or_have_a_farkas_proof(){
        let (t,d,h)=foil();let p=issue_raw_joint(&t,&d,true).unwrap();
        let mut count=[0,0];
        for mask in 0..1024 {
            let w:[[f64;2];5]=std::array::from_fn(|i|std::array::from_fn(|s|((mask>>(2*i+s))&1) as f64));
            let denominator=w[0][0]+w[1][1]+16.*(w[2][1]+w[3][0])+7.*w[4][1];
            let a=p.with_raw_budget(w).unwrap().score(&h).unwrap();
            assert_eq!(a.original.relation,JointStandardsRelation::MarginalsOnly);
            if denominator==0.{
                assert!(matches!(a.budget,BudgetOutcome::ImpossibleUnderLocks(_)));
                assert_eq!(a.budget.fits_scale(f64::MAX),Ok(Some(false)));count[0]+=1;
            }else{
                assert_eq!(minimum(&a.budget).scale,q(21,8).div(&f(denominator)));count[1]+=1;
            }
            check(&instrument(&t,&h,w),&a.budget);
        }
        assert_eq!(count,[32,992]);
    }
    #[test]
    fn original_compatibility_remains_zero_with_every_raw_bound_locked(){
        let (t,d,mut h)=foil();h.corrected_short_v=[13./4.;2];
        let p=issue_raw_joint(&t,&d,true).unwrap();let w=[[0.;2];5];
        let a=p.with_raw_budget(w).unwrap().score(&h).unwrap();
        assert_eq!(a.original.relation,JointStandardsRelation::JointlyCompatible);
        assert_eq!(minimum(&a.budget).scale,n(0));assert_eq!(a.budget.fits_scale(0.),Ok(Some(true)));
        check(&instrument(&t,&h,w),&a.budget);
        let w=[[0.,0.],[0.,0.],[0.,2.],[7.,0.],[0.,4.]];
        h.corrected_short_v=[23./8.;2];
        let first=p.with_raw_budget(w).unwrap().score(&h).unwrap();
        assert_eq!(minimum(&first.budget).scale,q(21,8*172));
        let w2=w.map(|v|v.map(|x|x*4.));
        let second=p.with_raw_budget(w2).unwrap().score(&h).unwrap();
        assert_eq!(minimum(&first.budget).scale,minimum(&second.budget).scale.mul(&n(4)));
        check(&instrument(&t,&h,w),&first.budget);check(&instrument(&t,&h,w2),&second.budget);
    }
    #[test]
    fn locked_nonnegative_physics_is_not_a_null_vector_residual(){
        let (t,d,mut h)=foil();h.second.single_terminal_v=[0.;2];h.second.array_terminal_v=[0.25;2];
        h.corrected_short_v=[0.;2]; // C=4, 16D=C+7S but the unrestricted solution needs r<0.
        let p=issue_raw_joint(&t,&d,true).unwrap();
        let w=[[0.;2];5];let a=p.with_raw_budget(w).unwrap().score(&h).unwrap();
        assert!(matches!(a.budget,BudgetOutcome::ImpossibleUnderLocks(_)));
        check(&instrument(&t,&h,w),&a.budget);
        let w=[[0.;2],[0.;2],[0.;2],[0.;2],[0.,1.]];let a=p.with_raw_budget(w).unwrap().score(&h).unwrap();
        // With fixed D and C their ratio still demands r<0: even a free SHORT does not help.
        assert!(matches!(a.budget,BudgetOutcome::ImpossibleUnderLocks(_)));
        check(&instrument(&t,&h,w),&a.budget);
    }
    fn err(e:&BudgetOutcome)->bool{e.fits_scale(f64::INFINITY).is_err() && e.fits_scale(-1.).is_err()}
    #[test]
    fn malformed_registration_and_unqualified_acquisition_do_not_become_budget_faults(){
        let (t,d,mut h)=foil();let p=issue_raw_joint(&t,&d,true).unwrap();
        for bad in [f64::NAN,f64::INFINITY,-0.25]{
            let mut w=[[1.;2];5];w[3][0]=bad;assert!(p.with_raw_budget(w).is_err());
        }
        let w=[[0.;2];5];let plan=p.with_raw_budget(w).unwrap();
        h.short.qualified=false;let y=plan.score(&h).unwrap();
        assert!(matches!(y.budget,BudgetOutcome::NoPrediction));assert_eq!(y.budget.fits_scale(0.),Ok(None));assert!(err(&y.budget));
        h.short.qualified=true;h.short.id="wrong".into();assert!(plan.score(&h).is_err());
        let (mut t,d,h)=foil();t.single_terminal_v=[15.;2];t.array_terminal_v=[1.;2];
        let p=issue_raw_joint(&t,&d,true).unwrap().with_raw_budget([[1.;2];5]).unwrap().score(&h).unwrap();
        assert!(matches!(p.budget,BudgetOutcome::NoPrediction));
    }
    // Independent projection from the complete raw inequality system.
    fn oracle(mut fs:Vec<RawFace>)->Option<Rat>{
        for j in [2,3,0,1] {
            let mut next:Vec<_>=fs.iter().filter(|v|v.a[j]==n(0)).cloned().collect();
            for p in fs.iter().filter(|v|v.a[j]>n(0)){
                for m in fs.iter().filter(|v|v.a[j]<n(0)){
                    let x=neg(&m.a[j]);let y=&p.a[j];
                    let face=RawFace{a:std::array::from_fn(|i|p.a[i].mul(&x).add(&m.a[i].mul(y))),b:p.b.mul(&x).add(&m.b.mul(y))};
                    if face.a.iter().all(|v|*v==n(0)) {
                        if face.b<n(0){return None}
                    }else{next.push(face)}
                }
            }
            fs=next;
        }
        let lower=fs.iter().filter(|v|v.a[4]<n(0)).map(|v|v.b.div(&v.a[4])).max().unwrap();
        fs.iter().all(|v|v.a[4].mul(&lower)<=v.b).then_some(lower)
    }
    #[test]
    fn signed_raw_five_coordinate_elimination_including_zero_short_and_wide_input_bands(){
        let mut n_min=0;let mut n_impossible=0;
        for ls in [-1.,1.] {for (j,m,hq) in [(-0.5,2,1.),(0.25,3,-1.),(0.,5,0.),(1.,2,0.)] {
            let t=raw(reg("t",1.,2,ls),[0.,0.25],if ls<0.{[-4.,-3.]}else{[3.,4.]});
            let d=HeldStandardsDesign{short:ShortRegistration{id:"sh".into(),total_current_a:hq,qualified:true},second:reg("h",2.,m,j)};
            let p=issue_raw_joint(&t,&d,true).unwrap();
            for seed in 0..24{
                let low=(seed as f64%5.)-2.;
                let h=HeldStandardsObserved{short:d.short.clone(),corrected_short_v:[low-0.25,low+0.5],
                    second:raw(d.second.clone(),[-1.,-0.75],[low-1.,low-0.625])};
                let w:[[f64;2];5]=std::array::from_fn(|i|std::array::from_fn(|s|
                    if seed%6==0 {0.}else{((seed*(i+1)+s+3*i)%4) as f64/2.}));
                let fs=instrument(&t,&h,w);
                let x=p.with_raw_budget(w).unwrap().score(&h).unwrap();
                check(&fs,&x.budget);
                match oracle(fs){
                    Some(y)=>{assert_eq!(minimum(&x.budget).scale,y);n_min+=1;}
                    None=>{assert!(matches!(x.budget,BudgetOutcome::ImpossibleUnderLocks(_)));n_impossible+=1;}
                }
            }
        }}
        assert_eq!(n_min+n_impossible,192);assert!(n_min>50 && n_impossible>10);
    }
}
