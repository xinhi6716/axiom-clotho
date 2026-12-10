//! Sharp finite-code design for one prospective, independently pinned Lipschitz bridge.
//!
//! Normalized model: z(t)=t on [0,2], |z'|<=1 a.e. (z absolutely continuous),
//! and z(4)=3 **externally known before issue**, not observed afterwards. One
//! attained probe is at p=2+s, 0<=s<1; the target z(3) is strictly future.
//! Paths are not coupled by further physics. A passive, nonperturbing probe
//! reports a code of Y=U+e, where U=p-z(p), e in [l,r] independently of the
//! entire path. An error specified in z coordinates must have its sign reversed.
//! This is an exact design calculation; it acquires nothing and verifies none
//! of the phase registration, rate, prior, sensing or delivery premises.
//!
//! Write V=1-s-(z(3)-z(p)), W=1-(z(4)-z(3)). Then U+V+W=1 with
//! 0<=U<=A=min(1,2s), 0<=V<=h=2(1-s), W>=0. Conversely every such triple
//! is attained by linear interpolation at 2,p,3,4 (delete duplicate t=2
//! when s=0). The target is 3-U-V. Given U in [a,b], its sharp section is
//! [3-min(1,b+h),3-a]. Ties at a cut may return either adjacent code;
//! end codes saturate. No unavailable target, hidden U, or realized e is input.
//!
//! Let d=r-l. If h+d<1, then A=1. For ANY k threshold bins, their
//! intersections with J=[r,1-h+l] cover J; one contains a segment [y0,y1]
//! of length at least |J|/k. U0=y0-r,V0=0 and U1=y1-l,V1=h are feasible
//! worlds giving the same code and targets h+d+y1-y0 apart. Equal cuts
//! of J attain that lower bound in every bin, including both tails. If
//! h+d>=1, even a continuous report has cold worst width 1: Y=r admits
//! U=0 and U=min(A,d), using the latter with V=min(h,1-U). Thus no
//! threshold design improves worst-case width. Qualification never implies
//! transport; absent a timely guarantee, the deadline worst stays cold.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;

/// Exact signed continued fraction: sign bit, then unsigned binary terms.
pub type AdcExact = (bool, Vec<String>);
pub type AdcRange = [AdcExact; 2];
/// [U,V,W,Y]. Error is Y-U; the same code (not necessarily the same error)
/// must explain the lower- and upper-target paths.
pub type AdcWitness = [AdcExact; 4];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForecastAdcSection {
    pub code: usize,
    /// None denotes an unreachable code, not an unbounded target.
    pub u_range_cf: Option<AdcRange>,
    pub target_range_cf: Option<AdcRange>,
    pub witnesses_cf: Option<[AdcWitness; 2]>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForecastAdcPartition {
    /// Raw Y thresholds; first and last bins saturate. A cut tie admits both.
    /// At s=0 the uniform analog range degenerates; equal cuts are allowed.
    pub cuts_cf: Vec<AdcExact>,
    pub worst_width_cf: AdcExact,
    pub sections: Vec<ForecastAdcSection>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForecastAdcPlan {
    pub status: &'static str,
    pub cold_target_cf: Option<AdcRange>,
    pub analog_worst_width_cf: Option<AdcExact>,
    /// Two attaining paths sharing the same exact analog observation.
    pub analog_witnesses_cf: Option<[AdcWitness; 2]>,
    /// The interval J of the partition lower-bound proof, when positive.
    pub pigeonhole_interval_cf: Option<AdcRange>,
    pub optimal: Option<ForecastAdcPartition>,
    pub uniform: Option<ForecastAdcPartition>,
    pub deadline_worst_width_cf: Option<AdcExact>,
}
fn i(x: i64) -> Rat { Rat::from_i64(x) }
fn range(a: &Rat, b: &Rat) -> AdcRange { [cf(a), cf(b)] }
fn witness(u: &Rat, v: &Rat, y: &Rat) -> AdcWitness {
    [cf(u), cf(v), cf(&i(1).sub(u).sub(v)), cf(y)]
}
fn cuts(start: &Rat, length: &Rat, k: usize) -> Vec<Rat> {
    let step=length.div(&i(k as i64));
    (1..k).map(|j| start.add(&step.mul(&i(j as i64)))).collect()
}
fn partition(edges: Vec<Rat>, amax: &Rat, h: &Rat, el: &Rat, er: &Rat) -> ForecastAdcPartition {
    let (zero,one,top)=(i(0),i(1),i(3));
    let mut worst=zero.clone();
    let mut sections=Vec::with_capacity(edges.len()+1);
    for j in 0..=edges.len() {
        let left=j.checked_sub(1).map(|ix| &edges[ix]);
        let right=edges.get(j);
        let a=left.map_or_else(|| zero.clone(), |t| zero.clone().max(t.sub(er)));
        let b=right.map_or_else(|| amax.clone(), |t| amax.clone().min(t.sub(el)));
        if a>b {
            sections.push(ForecastAdcSection {code:j, u_range_cf:None,target_range_cf:None,witnesses_cf:None});
            continue;
        }
        let vmax=h.clone().min(one.sub(&b));
        let low=top.sub(&b).sub(&vmax);
        let high=top.sub(&a);
        let observed = |u: &Rat| left.map_or_else(|| u.add(el), |t| u.add(el).max(t.clone()));
        sections.push(ForecastAdcSection {code:j, u_range_cf:Some(range(&a,&b)),target_range_cf:Some(range(&low,&high)),
            witnesses_cf:Some([witness(&b,&vmax,&observed(&b)),witness(&a,&zero,&observed(&a))])});
        worst=worst.max(high.sub(&low));
    }
    ForecastAdcPartition {cuts_cf:edges.iter().map(cf).collect(),worst_width_cf:cf(&worst),sections}
}
impl ForecastAdcPlan {
    /// Apply an *already known* optimal-plan code at issue. Missing, uncertain
    /// or late delivery returns the full cold range. The plan's transport
    /// guarantee is about the ex ante worst, not a substitute for a packet.
    /// An impossible code conflicts with the qualified model; do not tighten.
    pub fn target_for_code(&self, code: Option<usize>, attained_and_timely: bool) -> Result<Option<AdcRange>,String> {
        if !attained_and_timely || code.is_none() { return Ok(self.cold_target_cf.clone()); }
        let Some(p)=self.optimal.as_ref() else { return Ok(None); };
        let c=p.sections.get(code.unwrap()).ok_or("Code outside the frozen optimal partition")?;
        c.target_range_cf.clone().map(Some).ok_or("Code is unreachable under the qualified model".to_string())
    }
}
/// Uniform comparator cuts the same unbiased analog deficit range [0,A]
/// into k equal pieces, shifted to raw Y by the *same known* error midpoint.
/// When the analog comparator is already cold-optimal, retain its cuts.
/// `qualified` attests **all** model, registration, noise and independent
/// pre-issue endpoint facts above. `guaranteed_timely` is a separate assertion
/// about delivering an attained code at forecast issue strictly before t=3.
pub fn plan_forecast_adc(s: f64, error: [f64;2], bins: usize, qualified: bool, guaranteed_timely: bool)
    -> Result<ForecastAdcPlan,String> {
    if !s.is_finite() || !(0.0..1.0).contains(&s) || !(1..=64).contains(&bins)
        || !error.iter().all(|x| x.is_finite()) || error[0]>error[1] {
        return Err("Require finite 0<=s<1, ordered finite signed noise and 1..=64 codes".into());
    }
    if !qualified {
        return Ok(ForecastAdcPlan {status:"HOLD_UNQUALIFIED",cold_target_cf:None,analog_worst_width_cf:None,
            analog_witnesses_cf:None,pigeonhole_interval_cf:None,optimal:None,uniform:None,deadline_worst_width_cf:None});
    }
    let (z,one,two)=(i(0),i(1),i(2));
    let phase=Rat::from_f64(s);
    let amax=one.clone().min(two.mul(&phase));
    let h=two.mul(&one.sub(&phase));
    let (el,er)=(Rat::from_f64(error[0]),Rat::from_f64(error[1]));
    let d=er.sub(&el);
    let center=el.add(&er).div(&two);
    let uniform=partition(cuts(&center,&amax,bins),&amax,&h,&el,&er);
    let span=one.sub(&h).sub(&d);
    let (optimal,pigeonhole_interval_cf)=if span>z {
        (partition(cuts(&er,&span,bins),&amax,&h,&el,&er), Some(range(&er,&er.add(&span))))
    } else { (uniform.clone(),None) };
    let ub=amax.min(d);
    let vb=h.min(one.sub(&ub));
    let analog=ub.add(&vb);
    let deadline_worst_width_cf=Some(if guaranteed_timely { optimal.worst_width_cf.clone() } else { cf(&one) });
    Ok(ForecastAdcPlan { status:"QUALIFIED_PLAN",cold_target_cf:Some(range(&two,&i(3))),analog_worst_width_cf:Some(cf(&analog)),
        analog_witnesses_cf:Some([witness(&ub,&vb,&er),witness(&z,&z,&er)]),pigeonhole_interval_cf,
        optimal:Some(optimal),uniform:Some(uniform),deadline_worst_width_cf })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n:i64,d:i64)->Rat {i(n).div(&i(d))}
    fn val(x:&AdcExact)->Rat {
        let mut a=i(0);
        for t in x.1.iter().rev() {
            let b=t.bytes().fold(i(0),|v,c| v.mul(&i(2)).add(&i(i64::from(c-b'0'))));
            a=if a==i(0) {b} else {b.add(&i(1).div(&a))};
        }
        if x.0 {i(0).sub(&a)} else {a}
    }
    #[test] fn forecast_aware_beats_same_alphabet_not_an_oracle() {
        let p=plan_forecast_adc(0.75,[-0.0625,0.0625],2,true,true).unwrap();
        assert_eq!(p.analog_worst_width_cf,Some(cf(&q(5,8))));
        assert_eq!(p.deadline_worst_width_cf,Some(cf(&q(13,16))));
        assert_eq!(p.pigeonhole_interval_cf,Some(range(&q(1,16),&q(7,16))));
        let o=p.optimal.as_ref().unwrap(); assert_eq!(o.cuts_cf,vec![cf(&q(1,4))]);
        assert_eq!(o.worst_width_cf,cf(&q(13,16)));
        assert_eq!(o.sections[0].target_range_cf,Some(range(&q(35,16),&i(3))));
        assert_eq!(o.sections[1].target_range_cf,Some(range(&i(2),&q(45,16))));
        let u=p.uniform.as_ref().unwrap(); assert_eq!(u.cuts_cf,vec![cf(&q(1,2))]);
        assert_eq!(u.worst_width_cf,cf(&i(1)));
    }
    #[test] fn every_vertex_is_a_path_and_signed_observation_in_its_closed_code() {
        for (phase,l,r,k) in [(0.0,0.125,0.125,4),(0.125,-0.75,0.5,5),(0.5,-0.125,0.125,2),
                (0.625,0.25,0.375,3),(0.75,-0.375,-0.25,4),(0.875,-0.25,0.25,6),
                (0.984375,0.0,0.0,7),(0.984375,0.875,2.0,3),(0.5,-0.25,0.25,1)] {
            let s=Rat::from_f64(phase); let el=Rat::from_f64(l); let er=Rat::from_f64(r);
            let p=plan_forecast_adc(phase,[l,r],k,true,false).unwrap();
            for part in [p.optimal.unwrap(),p.uniform.unwrap()] {
                let cuts:Vec<_>=part.cuts_cf.iter().map(val).collect(); let mut worst=i(0);
                for sec in part.sections {
                    if let (Some(ends),Some(w))=(sec.target_range_cf,sec.witnesses_cf) {
                        assert!(val(&ends[0])<=val(&ends[1]));
                        worst=worst.max(val(&ends[1]).sub(&val(&ends[0])));
                        for side in 0..2 {
                            let [u,v,res,y]=w[side].clone().map(|x|val(&x)); let t=i(2).add(&s);
                            let zp=t.sub(&u);let z3=val(&ends[side]);
                            let dz1=zp.sub(&i(2));let dt2=i(3).sub(&t);let dz2=z3.sub(&zp);
                            assert!(i(0).sub(&s)<=dz1 && dz1<=s);
                            assert!(i(0).sub(&dt2)<=dz2 && dz2<=dt2);
                            assert!(i(-1)<=i(3).sub(&z3) && i(3).sub(&z3)<=i(1));
                            assert_eq!(v,dt2.sub(&dz2)); assert_eq!(res,i(1).sub(&i(3).sub(&z3)));
                            let e=y.sub(&u);assert!(el<=e && e<=er);
                            assert!(sec.code==0 || cuts[sec.code-1]<=y);assert!(sec.code==k-1 || y<=cuts[sec.code]);
                        }
                    }
                }
                assert_eq!(part.worst_width_cf,cf(&worst));
            }
            let analog=p.analog_witnesses_cf.unwrap();assert_eq!(analog[0][3],analog[1][3]);
            let a0=i(2).add(&val(&analog[0][2]));let a1=i(2).add(&val(&analog[1][2]));
            assert_eq!(p.analog_worst_width_cf,Some(cf(&a1.sub(&a0))));
        }
    }
    #[test] fn signed_offset_non_dyadic_cut_and_optimality_on_dense_grid() {
        let p=plan_forecast_adc(0.875,[-0.375,-0.25],3,true,true).unwrap();
        let part=p.optimal.unwrap(); assert_eq!(part.cuts_cf,vec![cf(&q(-1,24)),cf(&q(1,6))]);
        assert_eq!(part.worst_width_cf,cf(&q(7,12)));
        // All two-cut partitions on a grid including the analytical optimizer.
        // Score extrema directly on a bounded integer path lattice, not via the planner.
        let mut best=100;
        for t1 in -11..=10 { for t2 in t1+1..=28 {
            let mut low=[25;3]; let mut high=[-1;3];
            for u in 0..=24 {for v in 0..=(24-u).min(6) {for e in -9..= -6 {
                let y=u+e;
                for (j,hit) in [y<=t1,t1<=y&&y<=t2,t2<=y].into_iter().enumerate() {
                    if hit {low[j]=low[j].min(u+v);high[j]=high[j].max(u+v);}
                }
            }}}
            best=best.min((0..3).map(|j|high[j]-low[j]).max().unwrap());
        }}
        assert_eq!(best,14);
    }
    #[test] fn cold_fallback_unqualified_or_nonguaranteed_deliveries_are_not_forecasts() {
        let p=plan_forecast_adc(0.75,[-0.0625,0.0625],2,true,false).unwrap();
        assert_eq!(p.deadline_worst_width_cf,Some(cf(&i(1))));
        assert_eq!(p.target_for_code(Some(1),false).unwrap(),p.cold_target_cf);
        assert_eq!(p.target_for_code(None,true).unwrap(),p.cold_target_cf);
        assert_eq!(p.target_for_code(Some(0),true).unwrap(),p.optimal.as_ref().unwrap().sections[0].target_range_cf);
        assert!(p.target_for_code(Some(2),true).is_err());
        let h=plan_forecast_adc(0.75,[0.0,0.0],5,false,true).unwrap();
        assert!(h.cold_target_cf.is_none() && h.deadline_worst_width_cf.is_none() && h.optimal.is_none());
        assert!(h.target_for_code(Some(0),true).unwrap().is_none());
    }
    #[test] fn extremes_unhelpful_analog_and_single_code() {
        for (s,e,k) in [(0.0,[0.0,0.0],4),(0.25,[-0.25,0.125],4),(0.5,[0.0,0.0],8),
            (0.75,[-0.25,0.25],64),(0.875,[-0.75,0.125],4)] {
            let p=plan_forecast_adc(s,e,k,true,true).unwrap();
            assert_eq!(p.analog_worst_width_cf,Some(cf(&i(1))));assert_eq!(p.optimal,p.uniform);
            assert_eq!(p.deadline_worst_width_cf,Some(cf(&i(1))));
        }
        let p=plan_forecast_adc(0.875,[0.0,0.0],1,true,true).unwrap();
        assert_eq!(p.analog_worst_width_cf,Some(cf(&q(1,4)))); assert_eq!(p.deadline_worst_width_cf,Some(cf(&i(1))));
        for (s,e,k) in [(-0.1,[0.,0.],2),(1.,[0.,0.],2),(0.5,[1.,0.],2),(0.5,[f64::NAN,0.],2),
                         (0.5,[0.,f64::INFINITY],2),(0.5,[0.,0.],0),(0.5,[0.,0.],65)] {
            assert!(plan_forecast_adc(s,e,k,false,false).is_err());
        }
    }
}
