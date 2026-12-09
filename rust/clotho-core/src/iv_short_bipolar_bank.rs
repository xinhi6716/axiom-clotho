//! Select two **metal SHORT** current magnitudes before seeing voltages, then
//! profile the four delayed raw voltage bands at their actual signed currents.
//! This is not a current-setting recommendation or an RRAM bipolar sweep.
//!
//! At a qualified, common sense plane the net SHORT voltage is
//! `V(i) = o + a*i + k*i^3`. Stable offset `o` and net linear coefficient
//! `a` are unrestricted; `a` includes the metal's unknown linear term.
//! A metal or contact cubic is indistinguishable from the route cubic at
//! every amplitude, not just on a poor design. No fixture claim is issued
//! without an independent correction or exclusion of that nuisance.
//!
//! Current order throughout is **[+h,-h,+H,-H]**, 0<h<H. The ordinary odd
//! contrast is [−1/h,1/h,1/H,−1/H]/[2(H²−h²)]. Adding any multiple of
//! [1,1,−1,−1] keeps its response to [1,i,i³] equal to [0,0,1].
//! The design minimizes sum_i sigma_i |w_i| on this line. The objective is
//! piecewise linear and has a minimizer at a coefficient's zero (or at
//! zero adjustment in a tie). For a centered raw error box, linear-program
//! duality gives max k subject to |o+a*i+k*i³|<=sigma_i equal to this same
//! minimum. Thus the guaranteed worst-case radius is sharp even among
//! nonlinear estimators; it is not a posterior error bar. With equal sigma
//! it reduces to sigma/[h H (H−h)], minimized at h=H/2 for fixed H.
//!
//! The delayed result profiles the **same offset** across both polarities
//! and amplitudes. A nonempty result means only deterministic compatibility
//! with these already-qualified scalar laws and independent hard input bands.

use crate::iv_forest_rational::Rat;

/// Adjacent binary64 enclosure of a single exact rational; an absent side
/// denotes outward overflow. Decisions below are never made on these views.
pub type BipolarScalar = [Option<f64>; 2];

/// Positive amplitude and registered independent absolute voltage error
/// budgets at [+amplitude, -amplitude]. These are bounds, not RMS noise.
#[derive(Clone, Copy, Debug)]
pub struct ShortAmplitude {
    pub amplitude: f64,
    pub sigma: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct BipolarShortClaims {
    pub same_short_route_and_sense: bool,
    /// No drift/heating-induced coefficient change during the four reads.
    pub stable_offset_and_linear_term: bool,
    pub cubic_law_over_allowed_currents: bool,
    /// Opposite signs at the same attained magnitude, not just setpoints.
    pub symmetric_currents_qualified: bool,
    /// Any non-affine metal/contact contribution is independently absent or
    /// already removed within the supplied hard bands.
    pub metal_nonlinearity_corrected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BipolarPlanStatus {
    Issued,
    Unqualified,
    MetalCubicAliased,
}

#[derive(Clone, Debug)]
pub struct ShortPairDesign {
    pub inner_slot: usize,
    pub currents: [f64; 4],
    /// Exact-design coefficients as adjacent-float enclosures.
    pub coefficients: [BipolarScalar; 4],
    pub minimax_half_width: BipolarScalar,
    /// Same four inputs without exploiting a shared even offset.
    pub odd_only_half_width: BipolarScalar,
}

#[derive(Clone, Debug)]
struct Pair {
    currents: [f64; 4],
    sigma: [Rat; 4],
    odd: [Rat; 4],
    weights: [Rat; 4],
    risk: Rat,
    odd_risk: Rat,
}

#[derive(Clone, Debug)]
pub struct BipolarShortPlan {
    status: BipolarPlanStatus,
    pairs: Vec<Pair>,
    ranked: Vec<usize>,
}

fn integer(n: i64) -> Rat { Rat::from_i64(n) }
fn exact(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { integer(0).sub(x) }
fn abs(x: &Rat) -> Rat { if x < &integer(0) { neg(x) } else { x.clone() } }
fn half(x: &Rat) -> Rat { x.div(&integer(2)) }
fn span(w: &[Rat; 4], err: &[Rat; 4]) -> Rat {
    (0..4).fold(integer(0), |s, i| s.add(&abs(&w[i]).mul(&err[i])))
}
fn valid_level(x: ShortAmplitude) -> bool {
    x.amplitude.is_finite() && x.amplitude > 0.0 &&
        x.sigma.iter().all(|s| s.is_finite() && *s >= 0.0)
}

fn make_pair(low: ShortAmplitude, high: ShortAmplitude) -> Pair {
    let (h, big) = (exact(low.amplitude), exact(high.amplitude));
    let two_delta = integer(2).mul(&big.mul(&big).sub(&h.mul(&h)));
    let p = integer(1).div(&two_delta.mul(&h));
    let q = integer(1).div(&two_delta.mul(&big));
    let odd = [neg(&p), p, q.clone(), neg(&q)];
    let sigma = [low.sigma[0], low.sigma[1], high.sigma[0], high.sigma[1]].map(exact);
    let odd_risk = span(&odd, &sigma);
    let mut risk = odd_risk.clone();
    let mut weights = odd.clone();
    // Include the ordinary odd estimator and keep it on ties, so exactly
    // symmetric budgets never acquire an arbitrary offset-dependent contrast.
    for i in 0..4 {
        let t = if i<2 { neg(&odd[i]) } else { odd[i].clone() };
        let w = std::array::from_fn(|j| if j<2 {odd[j].add(&t)} else {odd[j].sub(&t)});
        let cost = span(&w, &sigma);
        if cost < risk { risk = cost; weights = w; }
    }
    Pair { currents:[low.amplitude,-low.amplitude,high.amplitude,-high.amplitude],
        sigma, odd, weights, risk, odd_risk }
}

/// Freeze a finite candidate roster and one outer amplitude. This function
/// accepts no measured voltages; budget, candidate and qualification choices
/// must be independent of subsequent readings. Slot means original input
/// position, not rank. All minimizers are returned, with input-order ties.
pub fn design_bipolar_short_bank(
    outer: ShortAmplitude, inner: &[ShortAmplitude], claims: BipolarShortClaims,
) -> Result<BipolarShortPlan,String> {
    if !valid_level(outer) || inner.is_empty() || inner.len()>96 {
        return Err("require one finite positive outer and 1..=96 candidate inner amplitudes, with finite nonnegative budgets".into());
    }
    for (i,&x) in inner.iter().enumerate() {
        if !valid_level(x) || x.amplitude>=outer.amplitude ||
            inner[..i].iter().any(|y| y.amplitude==x.amplitude) {
            return Err("inner amplitudes must be finite, positive, distinct, below the outer amplitude, and have valid budgets".into());
        }
    }
    let status = if !claims.metal_nonlinearity_corrected {
        BipolarPlanStatus::MetalCubicAliased
    } else if !(claims.same_short_route_and_sense && claims.stable_offset_and_linear_term &&
            claims.cubic_law_over_allowed_currents && claims.symmetric_currents_qualified) {
        BipolarPlanStatus::Unqualified
    } else { BipolarPlanStatus::Issued };
    if status!=BipolarPlanStatus::Issued {
        return Ok(BipolarShortPlan{status,pairs:vec![],ranked:vec![]});
    }
    let pairs:Vec<_>=inner.iter().map(|&x|make_pair(x,outer)).collect();
    let mut ranked:Vec<_>=(0..pairs.len()).collect();
    ranked.sort_by(|&i,&j| pairs[i].risk.cmp(&pairs[j].risk).then(i.cmp(&j)));
    Ok(BipolarShortPlan{status,pairs,ranked})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BipolarReadStatus {
    Compatible,
    IncompatibleCommonOffset,
    CurrentsDoNotMatch,
    BudgetExceeded,
    AcquisitionNotQualified,
}

#[derive(Clone, Debug)]
pub struct BipolarWitness {
    pub raw_voltages: [BipolarScalar;4],
    pub offset: BipolarScalar,
    /// Total linear coefficient; route and metal linear terms are not separated.
    pub combined_linear: BipolarScalar,
    pub cubic: BipolarScalar,
}

#[derive(Clone, Debug)]
pub struct BipolarReadResult {
    pub status: BipolarReadStatus,
    /// Profiled endpoints include attaining raw realizations (if compatible).
    pub endpoint_witnesses: Option<[BipolarWitness;2]>,
    /// Independent offsets by amplitude, same four input bands and odd law.
    /// It can exist even when no common offset can explain the packet.
    pub odd_only_range: Option<[BipolarScalar;2]>,
    support: Option<[Rat;2]>,
}

impl BipolarReadResult {
    /// None means no supported fit was returned; do not promote an unqualified
    /// acquisition or an incompatible whole packet to a point estimate.
    pub fn contains_cubic(&self, value:f64) -> Result<Option<bool>,String> {
        if !value.is_finite() {return Err("cubic query must be finite".into());}
        let k=exact(value);
        Ok(self.support.as_ref().map(|r|r[0]<=k && k<=r[1]))
    }
}

impl BipolarShortPlan {
    pub fn status(&self) -> BipolarPlanStatus {self.status}
    pub fn ranked_slots(&self) -> &[usize] {&self.ranked}
    pub fn best_slots(&self) -> &[usize] {
        let Some(&first)=self.ranked.first() else {return &[]};
        let n=self.ranked.iter().take_while(|&&i|self.pairs[i].risk==self.pairs[first].risk).count();
        &self.ranked[..n]
    }
    pub fn pair(&self, slot:usize) -> Option<ShortPairDesign> {
        let p=self.pairs.get(slot)?;
        Some(ShortPairDesign{inner_slot:slot,currents:p.currents,
            coefficients:std::array::from_fn(|i|p.weights[i].bracket()),
            minimax_half_width:p.risk.bracket(), odd_only_half_width:p.odd_risk.bracket()})
    }

    /// Delayed read with one closed hard voltage band at each *attained* signed
    /// current. Post-certification is separate from design qualification. A
    /// band's half-width may be below but not exceed its registered budget.
    /// The centers need not be equal or symmetric across polarities. The
    /// attainable set is closed; its endpoints are not rounded for scoring.
    pub fn profile(
        &self, slot:usize, attained:[f64;4], bands:[[f64;2];4], still_qualified:bool,
    ) -> Result<BipolarReadResult,String> {
        let Some(p)=self.pairs.get(slot) else { return Err("no issued pair at this slot".into()); };
        if attained.iter().any(|x|!x.is_finite()) ||
            bands.iter().any(|b|!b[0].is_finite() || !b[1].is_finite() || b[0]>b[1]) {
            return Err("require four finite currents and four finite ordered raw bands".into());
        }
        let hold=|status|BipolarReadResult{status,endpoint_witnesses:None,odd_only_range:None,support:None};
        if !still_qualified{return Ok(hold(BipolarReadStatus::AcquisitionNotQualified));}
        if attained!=p.currents{return Ok(hold(BipolarReadStatus::CurrentsDoNotMatch));}
        let b=bands.map(|x|x.map(exact));
        if b.iter().enumerate().any(|(i,x)| x[1].sub(&x[0])>integer(2).mul(&p.sigma[i])) {
            return Ok(hold(BipolarReadStatus::BudgetExceeded));
        }
        let odd_only_range=Some(std::array::from_fn(|side| (0..4).fold(integer(0),|s,i| {
            let j=if p.odd[i]<integer(0) {1-side}else{side};
            s.add(&p.odd[i].mul(&b[i][j]))
        }).bracket()));
        // u=2o must belong to both raw even sums. At fixed u each positive
        // voltage is in [Lp,Up] intersect [u-Un,u-Ln], independently by
        // amplitude; the negative voltage then equals u minus the positive.
        let lo=b[0][0].add(&b[1][0]).max(b[2][0].add(&b[3][0]));
        let hi=b[0][1].add(&b[1][1]).min(b[2][1].add(&b[3][1]));
        if lo>hi {return Ok(BipolarReadResult{status:BipolarReadStatus::IncompatibleCommonOffset,
            endpoint_witnesses:None,odd_only_range,support:None});}
        let mut knots=vec![lo.clone(),hi.clone()];
        for i in [0,2] {
            // The two possible switches of the max/min defining V(+i).
            for u in [b[i][0].add(&b[i+1][1]), b[i][1].add(&b[i+1][0])] {
                if lo<=u && u<=hi {knots.push(u);}
            }
        }
        let h=exact(p.currents[0]);
        let big=exact(p.currents[2]);
        let delta=big.mul(&big).sub(&h.mul(&h));
        let mut extremal:[Option<(Rat,BipolarWitness)>;2]=[None,None];
        for u in knots {
            let pos=|i:usize| [b[i][0].clone().max(u.sub(&b[i+1][1])),
                b[i][1].clone().min(u.sub(&b[i+1][0]))];
            let (small,large)=(pos(0),pos(2));
            let off=half(&u);
            for side in 0..2 {
                let (s,l)=(&small[1-side],&large[side]);
                let z=s.sub(&off).div(&h);
                let k=l.sub(&off).div(&big).sub(&z).div(&delta);
                if let Some((old,_))=&extremal[side] {
                    if (side==0 && k>=*old)||(side==1 && k<=*old){continue;}
                }
                let linear=z.sub(&k.mul(&h.mul(&h)));
                let w=BipolarWitness{raw_voltages:[s.bracket(),u.sub(s).bracket(),l.bracket(),u.sub(l).bracket()],
                    offset:off.bracket(),combined_linear:linear.bracket(),cubic:k.bracket()};
                extremal[side]=Some((k,w));
            }
        }
        // Every fixed-u endpoint function is piecewise affine. All switches
        // and both domain boundaries were visited. Convexity fills between.
        let [(lk,lw),(hk,hw)]=extremal.map(|x|x.expect("nonempty closed even-sum support"));
        Ok(BipolarReadResult{status:BipolarReadStatus::Compatible,endpoint_witnesses:Some([lw,hw]),
            odd_only_range,support:Some([lk,hk])})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn yes()->BipolarShortClaims {
        BipolarShortClaims{same_short_route_and_sense:true,stable_offset_and_linear_term:true,
            cubic_law_over_allowed_currents:true,symmetric_currents_qualified:true,
            metal_nonlinearity_corrected:true}
    }
    fn at(amplitude:f64, sigma:[f64;2])->ShortAmplitude {ShortAmplitude{amplitude,sigma}}
    fn q(n:i64,d:i64)->Rat {integer(n).div(&integer(d))}
    fn finite(x:&BipolarScalar)->f64 {
        assert_eq!(x[0],x[1]);
        x[0].unwrap()
    }
    fn plan(h:f64,big:f64,err:[f64;4])->BipolarShortPlan {
        design_bipolar_short_bank(at(big,[err[2],err[3]]),&[at(h,[err[0],err[1]])],yes()).unwrap()
    }
    #[test]
    fn finite_bank_equal_errors_ranking_ties_and_sub_ulp_decisions() {
        let image=[3.,1.,2.].map(|i|at(i,[1.;2]));
        let f=design_bipolar_short_bank(at(4.,[1.;2]),&image,yes()).unwrap();
        assert_eq!(f.ranked_slots(),&[2,0,1]); assert_eq!(f.best_slots(),&[2]);
        for (i,expected) in [q(1,12),q(1,12),q(1,16)].iter().enumerate() {
            let p=f.pair(i).unwrap();
            assert_eq!(p.minimax_half_width,expected.bracket());
            assert_eq!(p.odd_only_half_width,p.minimax_half_width);
        }
        let f=design_bipolar_short_bank(at(4.,[1.;2]),&image[..2],yes()).unwrap();
        assert_eq!(f.best_slots(),&[0,1]);
        let i1=f64::from_bits(1.0f64.to_bits()+1);
        let i2=f64::from_bits(1.0f64.to_bits()+2);
        let f=design_bipolar_short_bank(at(2.,[1.;2]),&[at(i2,[1.;2]),at(i1,[1.;2])],yes()).unwrap();
        assert_eq!(f.pair(1).unwrap().minimax_half_width,f.pair(0).unwrap().minimax_half_width);
        assert_eq!(f.best_slots(),&[1]);
    }
    #[test]
    fn unequal_polarity_minimax_discards_one_noisy_read_but_tests_it_later() {
        let f=plan(1.,2.,[9.,1.,1.,1.]); let p=&f.pairs[0];
        assert_eq!(p.risk,q(2,3)); assert_eq!(p.odd_risk,q(11,6));
        assert_eq!(p.weights,[integer(0),q(1,3),q(-1,12),q(-1,4)]);
        let b=[[-9.,9.],[-1.,1.],[-1.,1.],[-1.,1.]];
        let r=f.profile(0,p.currents,b,true).unwrap();
        assert_eq!(r.support,Some([q(-2,3),q(2,3)]));
        assert_eq!(r.odd_only_range,Some([q(-11,6).bracket(),q(11,6).bracket()]));
        // Coefficient zero does not license ignoring this read for lack of fit.
        let bad=f.profile(0,p.currents,[[15.;2],[0.;2],[0.;2],[0.;2]],true).unwrap();
        assert_eq!(bad.status,BipolarReadStatus::IncompatibleCommonOffset);
        assert!(bad.odd_only_range.is_some()); assert!(bad.support.is_none());
    }
    #[test]
    fn unknown_affine_terms_do_not_leak_into_signed_cubic_or_polarity() {
        let f=plan(0.5,2.,[4.;4]); let x=f.pairs[0].currents;
        for offset in [-100.,0.,1.5] { for slope in [-3.25,0.,321.] {
            for k in [-0.5,0.,0.25] {
                let raw=x.map(|i|offset+slope*i+k*i*i*i);
                let r=f.profile(0,x,raw.map(|v|[v,v]),true).unwrap();
                assert_eq!(r.contains_cubic(k).unwrap(),Some(true));
                assert_eq!(r.contains_cubic(k+0.125).unwrap(),Some(false));
                let ws=r.endpoint_witnesses.unwrap();
                for w in ws {
                    assert_eq!(w.raw_voltages.map(|a|finite(&a)),raw);
                    assert_eq!(finite(&w.cubic),k);
                    assert_eq!(finite(&w.combined_linear),slope);
                    assert_eq!(finite(&w.offset),offset);
                }
            }
        }}
    }
    #[test]
    fn even_sum_contact_is_attained_despite_nonzero_bands() {
        let f=plan(1.,2.,[2.;4]); let x=f.pairs[0].currents;
        // Sum of the first pair is in [0,2]; second sum in [2,4]. At contact
        // only raw [1,1,1,1] works, although both separate differences vary.
        let r=f.profile(0,x,[[0.,1.],[0.,1.],[1.,2.],[1.,2.]],true).unwrap();
        assert_eq!(r.support,Some([integer(0),integer(0)]));
        assert_eq!(r.odd_only_range,Some([q(-1,4).bracket(),q(1,4).bracket()]));
        assert!(r.endpoint_witnesses.unwrap().iter().all(|w|w.offset==exact(1.).bracket()));
        let u=f64::from_bits(1.0f64.to_bits()+1);
        let s=f.profile(0,x,[[0.,1.],[0.,1.],[u,2.],[1.,2.]],true).unwrap();
        assert_eq!(s.status,BipolarReadStatus::IncompatibleCommonOffset);
    }
    // Independent oracle: one affine hyperplane in four raw voltages. Its
    // intersection with a bounded box, if nonempty, has a vertex with three
    // box faces active. No even-sum switches or weighted-median search here.
    fn oracle(x:[f64;4],b:[[f64;2];4])->Option<[Rat;2]> {
        let mut ks=Vec::new();
        let s=[1,1,-1,-1];
        let (h,big)=(exact(x[0]),exact(x[2]));
        let d=big.mul(&big).sub(&h.mul(&h));
        for free in 0..4 { for mask in 0..8 {
            let mut v=std::array::from_fn::<_,4,_>(|_|integer(0));
            let mut fixed=integer(0); let mut bit=0;
            for i in 0..4 {if i!=free {
                v[i]=exact(b[i][(mask>>bit)&1]); bit+=1;
                fixed=fixed.add(&integer(s[i]).mul(&v[i]));
            }}
            v[free]=integer(-s[free]).mul(&fixed);
            if v[free]<exact(b[free][0]) || v[free]>exact(b[free][1]) {continue;}
            let z1=half(&v[0].sub(&v[1])).div(&h);
            let z2=half(&v[2].sub(&v[3])).div(&big);
            ks.push(z2.sub(&z1).div(&d));
        }}
        ks.sort();
        Some([ks.first()?.clone(),ks.last()?.clone()])
    }
    #[test]
    fn independent_polytope_oracle_sharp_centered_risk_and_shifted_packets() {
        let mut inconsistent=0;
        for code in 0..256 {
            let err=std::array::from_fn(|i|((code>>(2*i))&3) as f64);
            let f=plan(1.,2.,err);let p=&f.pairs[0];
            for displacement in [0,1,2] {
                let b=std::array::from_fn(|i|{
                    let v=if displacement==0 {0.} else {
                        ((code+3*i+2*displacement)%9) as f64 - 4.0
                    };[v-err[i],v+err[i]]
                });
                let r=f.profile(0,p.currents,b,true).unwrap();
                assert_eq!(r.support,oracle(p.currents,b));
                if displacement==0 {assert_eq!(r.support,Some([neg(&p.risk),p.risk.clone()]));}
                if r.support.is_none(){inconsistent+=1;}
                if let Some([lo,hi])=&r.support {
                    assert!(hi.sub(lo)<=integer(2).mul(&p.risk));
                    for w in r.endpoint_witnesses.unwrap() {
                        let v=w.raw_voltages.map(|b|finite(&b));
                        assert!(v.iter().zip(b).all(|(&value,l)|l[0]<=value&&value<=l[1]));
                        assert_eq!(v[0]+v[1],v[2]+v[3]);
                        let k=half(&exact(v[2]-v[3])).div(&integer(2))
                            .sub(&half(&exact(v[0]-v[1]))).div(&integer(3));
                        assert_eq!(w.cubic,k.bracket());
                    }
                }
            }
        }
        assert!(inconsistent>0);
    }
    #[test]
    fn unknown_metal_cubic_is_exactly_aliased_at_any_amplitude() {
        let mut c=yes();c.metal_nonlinearity_corrected=false;
        let f=design_bipolar_short_bank(at(4.,[1.;2]),&[at(1.,[1.;2])],c).unwrap();
        assert_eq!(f.status(),BipolarPlanStatus::MetalCubicAliased);assert!(f.ranked_slots().is_empty());
        // Synthetic twins generate exactly the same total cubic over a bank.
        for i in [-3.,-2.,-0.5,0.5,2.,3.] {
            let v=|fixture:f64,metal:f64| 3.+7.*i+(fixture+metal)*i*i*i;
            assert_eq!(v(0.5,0.25),v(0.125,0.625));
        }
        for i in 0..4 {
            let mut c=yes(); match i {0=>c.same_short_route_and_sense=false,
                1=>c.stable_offset_and_linear_term=false,2=>c.symmetric_currents_qualified=false,
                _=>c.cubic_law_over_allowed_currents=false}
            let f=design_bipolar_short_bank(at(4.,[1.;2]),&[at(1.,[1.;2])],c).unwrap();
            assert_eq!(f.status(),BipolarPlanStatus::Unqualified);assert!(f.pair(0).is_none());
        }
    }
    #[test]
    fn packet_guards_and_frozen_roster_do_not_silently_repair_mismatches() {
        let c=yes(); let outer=at(4.,[1.;2]); let a=at(1.,[1.;2]);
        assert!(design_bipolar_short_bank(outer,&[],c).is_err());
        assert!(design_bipolar_short_bank(outer,&[a,a],c).is_err());
        for v in [0.,-1.,4.,f64::NAN,f64::INFINITY] {
            assert!(design_bipolar_short_bank(outer,&[at(v,[1.;2])],c).is_err());
        }
        assert!(design_bipolar_short_bank(outer,&[at(1.,[1.,-1.])],c).is_err());
        let f=design_bipolar_short_bank(outer,&[a],c).unwrap();
        let x=f.pairs[0].currents;
        assert_eq!(f.profile(0,x,[[0.;2];4],false).unwrap().status,BipolarReadStatus::AcquisitionNotQualified);
        let mut mismatch=x;mismatch[1]=-1.125;
        assert_eq!(f.profile(0,mismatch,[[0.;2];4],true).unwrap().status,BipolarReadStatus::CurrentsDoNotMatch);
        let mut b=[[-1.,1.];4];b[2][1]=f64::from_bits(1.0f64.to_bits()+1);
        assert_eq!(f.profile(0,x,b,true).unwrap().status,BipolarReadStatus::BudgetExceeded);
        b[0]=[1.,-1.];assert!(f.profile(0,x,b,true).is_err());
        assert!(f.profile(1,x,[[0.;2];4],true).is_err());
    }
}
