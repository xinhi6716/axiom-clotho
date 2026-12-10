//! Condition a difference of two attained weighted means on a **third**,
//! independently observed finite-aperture mean of the same zero trace.
//! The reference band is an absolute voltage band, not a point constraint
//! at its mean timestamp. The endpoint offsets must both equal the supplied
//! value. No instrument rate, measurement weights or independence is inferred.
//!
//! On the sorted union of knots, increments d_i obey |d_i| <= L*dt_i and
//! sum d_i=0. Every such vector is realized by linear interpolation. If A
//! is the right-tail mass of the first aperture minus the second and B the
//! right-tail mass of the reference, contrast=A·d, reference=zero+B·d.
//! For a multiplier m, maximize (A+m*B)·d by filling increment capacities
//! in decreasing coefficient order. Ties sorted by ±B produce the two
//! reference extrema on this supporting face. Their convex combinations
//! are actual joint traces, not independent fits. Only order exchanges of
//! two affine coefficients can change this face; all exchanges are exact
//! rational numbers. Reverse A to obtain the minimum without assuming the
//! reference band is symmetric.

use super::{cf,ApertureTimeAtom,Exact,Rat};
use std::collections::{BTreeMap,BTreeSet};

type Band = [Rat;2];

#[derive(Clone,Debug)]
struct Path {
    increments: Vec<Rat>,
    contrast: Rat,
    reference: Rat,
}

#[derive(Clone,Debug)]
struct Design {
    times: Vec<Rat>,
    capacity: Vec<Rat>,
    a: Vec<Rat>,
    b: Vec<Rat>,
    center: Rat,
    // Required ending minus starting offset. The legacy equal-pin API uses zero.
    end_change: Rat,
}

/// Conditional extrema and two full piecewise-linear, jointly attaining paths.
#[derive(Clone,Debug)]
pub struct ReferenceContrast {
    status: &'static str,
    /// Unconditioned feasible reference means on the original registered design.
    reference_support: Option<Band>,
    endpoints: Option<[Path;2]>,
    times: Vec<Rat>,
    center: Rat,
}
impl ReferenceContrast {
    pub fn status(&self)->&'static str { self.status }
    pub fn reference_support_cf(&self)->Option<[Exact;2]> {
        self.reference_support.as_ref().map(|b|[cf(&b[0]),cf(&b[1])])
    }
    /// Signed minimum, maximum; a displaced reference band can break symmetry.
    pub fn bounds_cf(&self)->Option<[Exact;2]> {
        self.endpoints.as_ref().map(|p|[cf(&p[0].contrast),cf(&p[1].contrast)])
    }
    /// Reference means realized by the minimum and maximum *contrast* paths.
    pub fn attained_reference_cf(&self)->Option<[Exact;2]> {
        self.endpoints.as_ref().map(|p|[cf(&p[0].reference),cf(&p[1].reference)])
    }
    /// Exact [time,zero] at all endpoints and all three apertures' atoms.
    pub fn witness_paths_cf(&self)->Option<[Vec<[Exact;2]>;2]> {
        self.endpoints.as_ref().map(|paths|std::array::from_fn(|i|{
            let mut y=self.center.clone();
            self.times.iter().enumerate().map(|(j,t)|{
                let point=[cf(t),cf(&y)];
                if let Some(inc)=paths[i].increments.get(j) {y=y.add(inc);}
                point
            }).collect()
        }))
    }
}

fn zero()->Rat {Rat::from_i64(0)}
fn signed(x:&Rat,up:bool)->Rat {if up {x.clone()} else {zero().sub(x)}}
fn dot(a:&[Rat],b:&[Rat])->Rat {
    a.iter().zip(b).fold(zero(),|s,(x,y)|s.add(&x.mul(y)))
}
impl Design {
    fn at(&self,d:Vec<Rat>)->Path {
        Path{contrast:dot(&self.a,&d),reference:self.center.add(&dot(&self.b,&d)),increments:d}
    }

    // Translate d_i to fills d_i + cap_i. Their exact total is
    // sum(cap_i) + (last_zero - first_zero), even for unequal endpoints.
    // Callers must first establish abs(end_change) <= sum(cap_i).
    fn pick(&self,key:&[Rat],secondary:&[Rat])->Path {
        let mut order:Vec<_>=(0..self.capacity.len()).collect();
        order.sort_by(|&i,&j|key[j].cmp(&key[i]).then(secondary[j].cmp(&secondary[i])).then(i.cmp(&j)));
        let mut left=self.capacity.iter().fold(self.end_change.clone(),|x,y|x.add(y));
        let mut d=vec![zero();order.len()];
        for i in order {
            let cap=&self.capacity[i];
            let fill=left.clone().min(cap.add(cap));
            left=left.sub(&fill);
            d[i]=fill.sub(cap);
        }
        debug_assert_eq!(left,zero());
        self.at(d)
    }

    fn face(&self,a:&[Rat],m:&Rat,negative_b:&[Rat])->[Path;2] {
        let key:Vec<_>=a.iter().zip(&self.b).map(|(x,y)|x.add(&m.mul(y))).collect();
        [self.pick(&key,negative_b),self.pick(&key,&self.b)]
    }

    fn mix(&self,face:[Path;2],want:&Rat)->Path {
        let [lo,hi]=face;
        if &lo.reference==want {return lo;}
        if &hi.reference==want {return hi;}
        debug_assert!(lo.reference<*want && *want<hi.reference);
        let p=want.sub(&lo.reference).div(&hi.reference.sub(&lo.reference));
        self.at(lo.increments.iter().zip(&hi.increments).map(|(x,y)|x.add(&p.mul(&y.sub(x)))).collect())
    }

    fn optimum(&self,up:bool,band:&Band,negative_b:&[Rat])->Result<Path,String>{
        let a:Vec<_>=self.a.iter().map(|x|signed(x,up)).collect();
        let at_zero=self.face(&a,&zero(),negative_b);
        let lo=band[0].clone().max(at_zero[0].reference.clone());
        let hi=band[1].clone().min(at_zero[1].reference.clone());
        if lo<=hi {return Ok(self.mix(at_zero,&lo));}
        // The supporting optimum over the strip must meet the nearer edge;
        // otherwise a segment towards the unrestricted optimum improves it.
        let want=if at_zero[1].reference<band[0] {&band[0]} else {&band[1]};
        for edge in [negative_b,self.b.as_slice()] {
            let x=self.pick(edge,&a);
            if x.reference==*want {return Ok(x);}
        }
        let mut exchanges=BTreeSet::new();
        for i in 0..a.len() {
            for j in 0..i {
                let delta=self.b[i].sub(&self.b[j]);
                if delta!=zero() {
                    exchanges.insert(a[j].sub(&a[i]).div(&delta));
                }
            }
        }
        let slopes:Vec<_>=exchanges.into_iter().collect();
        let (mut left,mut right)=(0,slopes.len());
        while left<right {
            let mid=left+(right-left)/2;
            let faces=self.face(&a,&slopes[mid],negative_b);
            if *want<faces[0].reference {right=mid;}
            else if *want>faces[1].reference {left=mid+1;}
            else {return Ok(self.mix(faces,want));}
        }
        Err("reference face reconstruction failed despite nonempty exact feasible support".into())
    }
}

// Normalize the three finite operators once. Both retrospective conditioning
// and prospective read design use this same exact raw-knot geometry.
fn reference_design(
    first:&[ApertureTimeAtom], second:&[ApertureTimeAtom], reference:&[ApertureTimeAtom],
    endpoint_times_s:[f64;2], same_endpoint_zero_v:f64, rate_v_per_s:Option<f64>,
)->Result<Option<Design>,String> {
    let [start,end]=endpoint_times_s;
    if !start.is_finite() || !end.is_finite() || start>=end || !same_endpoint_zero_v.is_finite()
        || rate_v_per_s.map_or(false,|r|!r.is_finite()||r<0.)
        || [first,second,reference].iter().any(|v|v.is_empty()||v.len()>64) {
        return Err("expected finite positive time span, common finite endpoint, nonnegative optional rate and 1..64 attained atoms per read".into());
    }
    let f=Rat::from_f64;
    let mut mass=BTreeMap::from([(f(start),[zero(),zero()]),(f(end),[zero(),zero()])]);
    for (measure,axis,sign) in [(first,0,1_i64),(second,0,-1_i64),(reference,1,1_i64)] {
        let total:i64=measure.iter().map(|a|i64::from(a.weight)).sum();
        for a in measure {
            if !a.time_s.is_finite() || a.time_s<start || a.time_s>end || a.weight==0 {
                return Err("positive mass and attained atom times inside closed span required".into());
            }
            let coeff=Rat::from_i64(sign*i64::from(a.weight)).div(&Rat::from_i64(total));
            let x=&mut mass.entry(f(a.time_s)).or_insert_with(||[zero(),zero()])[axis];
            *x=x.add(&coeff);
        }
    }
    if mass.len()>65 {return Err("combined aperture grid exceeds 64 positive time intervals".into());}
    let center=f(same_endpoint_zero_v);
    let Some(rate)=rate_v_per_s else {return Ok(None);};
    let rate=f(rate);
    let (times,weights):(Vec<_>,Vec<_>)=mass.into_iter().unzip();
    let size=times.len()-1;
    let mut design=Design{times,a:vec![zero();size],b:vec![zero();size],capacity:vec![zero();size],center:center.clone(),end_change:zero()};
    let mut tail=[zero(),zero()];
    for i in (0..size).rev() {
        tail=[tail[0].add(&weights[i+1][0]),tail[1].add(&weights[i+1][1])];
        design.a[i]=tail[0].clone();design.b[i]=tail[1].clone();
        design.capacity[i]=rate.mul(&design.times[i+1].sub(&design.times[i]));
    }
    Ok(Some(design))
}

/// All times, rates, offsets and hard bounds are exact binary64 inputs.
/// Duplicate times merge within and across acquired operators. Up to 64
/// atoms per read and 64 positive time intervals on the combined grid.
/// A missing independent measurement or rate is HOLD, never a zero value.
/// Distinct acquisitions may legitimately have identical attained operators.
pub fn condition_aperture_drift(
    first:&[ApertureTimeAtom], second:&[ApertureTimeAtom], reference:&[ApertureTimeAtom],
    endpoint_times_s:[f64;2], same_endpoint_zero_v:f64, rate_v_per_s:Option<f64>,
    reference_mean_v:Option<[f64;2]>, independently_qualified:bool,
)->Result<ReferenceContrast,String> {
    if reference_mean_v.map_or(false,|[l,h]|!l.is_finite()||!h.is_finite()||l>h) {
        return Err("finite ordered absolute reference band required".into());
    }
    let design=reference_design(first,second,reference,endpoint_times_s,same_endpoint_zero_v,rate_v_per_s)?;
    let f=Rat::from_f64;
    let center=f(same_endpoint_zero_v);
    let empty=|status,reference_support|ReferenceContrast{status,reference_support,endpoints:None,times:Vec::new(),center:center.clone()};
    if !independently_qualified {return Ok(empty("unqualified_reference_aperture",None));}
    let Some(design)=design else {return Ok(empty("missing_drift_rate",None));};
    let Some(band)=reference_mean_v else {return Ok(empty("missing_reference_band",None));};
    let negative_b:Vec<_>=design.b.iter().map(|x|zero().sub(x)).collect();
    let raw=[design.pick(&negative_b,&design.a).reference,design.pick(&design.b,&design.a).reference];
    let allowed=[raw[0].clone().max(f(band[0])),raw[1].clone().min(f(band[1]))];
    if allowed[0]>allowed[1] {return Ok(empty("incompatible_reference_band",Some(raw)));}
    let endpoints=[design.optimum(false,&allowed,&negative_b)?,design.optimum(true,&allowed,&negative_b)?];
    Ok(ReferenceContrast{status:"issued",reference_support:Some(raw),endpoints:Some(endpoints),times:design.times,center})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn atoms(ts:&[(f64,u32)])->Vec<ApertureTimeAtom>{
        ts.iter().map(|&(time_s,weight)|ApertureTimeAtom{time_s,weight}).collect()
    }
    fn sym(x:f64)->[f64;2]{[-x,x]}
    fn check_path(p:&Path,design:&ReferenceContrast,measures:[&[ApertureTimeAtom];3],rate:f64,observed:[f64;2]){
        let mut y=design.center.clone();
        let mut trace=BTreeMap::new();
        for (i,t) in design.times.iter().enumerate() {
            trace.insert(t.clone(),y.clone());
            if let Some(d)=p.increments.get(i) {
                let cap=Rat::from_f64(rate).mul(&design.times[i+1].sub(t));
                assert!(*d<=cap && *d>=zero().sub(&cap));
                y=y.add(d);
            }
        }
        assert_eq!(y,design.center);
        let mean=|data:&[ApertureTimeAtom]|{
            let mass: i64=data.iter().map(|a|i64::from(a.weight)).sum();
            data.iter().fold(zero(),|s,a|s.add(&trace[&Rat::from_f64(a.time_s)].mul(&Rat::from_i64(i64::from(a.weight)))))
                .div(&Rat::from_i64(mass))
        };
        assert_eq!(mean(measures[0]).sub(&mean(measures[1])),p.contrast);
        assert_eq!(mean(measures[2]),p.reference);
        assert!(p.reference>=Rat::from_f64(observed[0]) && p.reference<=Rat::from_f64(observed[1]));
    }

    #[test]
    fn independent_average_is_not_a_midpoint_pin_and_one_sided_data_breaks_symmetry(){
        let a=atoms(&[(0.5,1)]);let b=atoms(&[(0.,1),(1.,1)]);
        let r=atoms(&[(0.75,1),(0.25,1),(0.25,1),(0.75,1)]);
        let issue=|r:&[ApertureTimeAtom],band|condition_aperture_drift(&a,&b,r,[0.,1.],2.,Some(1.),Some(band),true).unwrap();
        for (val,expected) in [(2.,sym(0.25)),(2.125,[-0.125,0.375]),(1.875,[-0.375,0.125])] {
            let p=issue(&r,[val;2]);
            assert_eq!(p.bounds_cf(),Some(expected.map(|v|cf(&Rat::from_f64(v)))));
            for e in p.endpoints.as_ref().unwrap() {check_path(e,&p,[&a,&b,&r],1.,[val;2]);}
        }
        let p=issue(&a,[2.;2]);
        assert_eq!(p.bounds_cf(),Some([cf(&zero()),cf(&zero())]));
        let p=issue(&r,[1.,3.]);assert_eq!(p.bounds_cf(),Some(sym(0.5).map(|x|cf(&Rat::from_f64(x)))));
        assert_eq!(p.reference_support_cf(),Some([1.75,2.25].map(|x|cf(&Rat::from_f64(x)))));
    }

    #[test]
    fn inconsistent_reference_is_separate_from_missing_or_unqualified_evidence(){
        let a=atoms(&[(0.25,1),(0.75,1)]);let s=atoms(&[(0.,1)]);
        let run=|rate,band,ok|condition_aperture_drift(&a,&s,&a,[0.,1.],0.,rate,band,ok);
        let eps=f64::from_bits(0.25f64.to_bits()+1);
        let p=run(Some(1.),Some([eps;2]),true).unwrap();
        assert_eq!(p.status(),"incompatible_reference_band");
        assert!(p.bounds_cf().is_none() && p.witness_paths_cf().is_none());
        assert_eq!(p.reference_support_cf(),Some(sym(0.25).map(|x|cf(&Rat::from_f64(x)))));
        assert_eq!(run(Some(1.),Some([0.25;2]),true).unwrap().bounds_cf(),Some([cf(&Rat::from_f64(0.25)),cf(&Rat::from_f64(0.25))]));
        assert_eq!(run(Some(1.),None,true).unwrap().status(),"missing_reference_band");
        assert_eq!(run(None,Some([0.;2]),true).unwrap().status(),"missing_drift_rate");
        assert_eq!(run(None,None,false).unwrap().status(),"unqualified_reference_aperture");
        assert!(run(None,Some([1.,0.]),false).is_err());
        assert!(run(Some(-1.),None,false).is_err());
        assert!(condition_aperture_drift(&a,&s,&atoms(&[(0.3,0)]),[0.,1.],0.,None,None,false).is_err());
        let l:Vec<_>=(1..=64).map(|i|ApertureTimeAtom{time_s:f64::from(i)/128.,weight:1}).collect();
        assert!(condition_aperture_drift(&l,&s,&a,[0.,1.],0.,Some(1.),Some(sym(1.)),true).is_err());
        let m=atoms(&[(0.5,1)]);
        let z=condition_aperture_drift(&m,&s,&s,[0.,1.],0.,Some(f64::from_bits(1)),Some([0.;2]),true).unwrap();
        let h=Rat::from_f64(f64::from_bits(1)).div(&Rat::from_i64(2));
        assert_eq!(z.bounds_cf(),Some([cf(&zero().sub(&h)),cf(&h)]));
        assert_eq!(run(Some(0.),Some([0.;2]),true).unwrap().status(),"issued");
    }

    fn det(m:[[i64;3];3])->i64 {
        let [a,b,c]=m;
        a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    }
    /// Different coordinates/algorithm: three raw interior heights, feasibility
    /// vertices from three active original slope/band planes by integer Cramer.
    fn oracle(a:[i64;5],b:[i64;5],r:[i64;5],q:[i64;2])->Option<[Rat;2]>{
        let mut facets:Vec<([i64;3],i64)>=Vec::new();
        for row in [[1,0,0],[-1,1,0],[0,-1,1],[0,0,-1]] {
            facets.push((row,1));facets.push((row.map(|v|-v),1));
        }
        let total:i64=r.iter().sum();
        for (sgn,side) in [(-1,q[0]),(1,q[1])] {
            facets.push(([4*sgn*r[1],4*sgn*r[2],4*sgn*r[3]],sgn*side*total));
        }
        let mut out:Option<[Rat;2]>=None;
        for i in 0..facets.len(){for j in 0..i{for k in 0..j{
            let mat=[facets[i].0,facets[j].0,facets[k].0];
            let den=det(mat);if den==0 {continue;}
            let d=[facets[i].1,facets[j].1,facets[k].1];
            let z:[i64;3]=std::array::from_fn(|col|{let mut mat=mat;for m in 0..3{mat[m][col]=d[m];}det(mat)*den.signum()});
            let den=den.abs();
            if facets.iter().any(|(w,c)| (0..3).map(|y|w[y]*z[y]).sum::<i64>()>*c*den){continue;}
            let mean=|w:[i64;5]|Rat::from_i64((0..3).map(|h|z[h]*w[h+1]).sum())
                .div(&Rat::from_i64(den*w.iter().sum::<i64>()));
            let value=mean(a).sub(&mean(b));
            out=Some(match out {Some([l,h])=>[l.min(value.clone()),h.max(value)],None=>[value.clone(),value]});
        }}}
        out
    }
    #[test]
    fn compare_exact_raw_knot_vertex_oracle_with_asymmetric_bands_and_extremal_paths(){
        let make=|w:[i64;5]|w.iter().enumerate().map(|(i,&x)|ApertureTimeAtom{time_s:i as f64,weight:x as u32}).collect::<Vec<_>>();
        let (mut feasible,mut rejected,mut asymmetric)=(0,0,0);
        for seed in 0..24_i64{
            let weights=|r:i64|std::array::from_fn(|i|1+(seed*(r+1)+r*r*(i as i64+1)+seed*i as i64)%7);
            let (a,b,r)=(weights(1),weights(3),weights(5));
            let (aa,bb,rr)=(make(a),make(b),make(r));
            for q in [[-2,1],[1,1],[-1,-1],[0,0],[3,4],[6,7]]{
                let band=q.map(|v|v as f64/4.);
                let p=condition_aperture_drift(&aa,&bb,&rr,[0.,4.],0.,Some(1.),Some(band),true).unwrap();
                let truth=oracle(a,b,r,q);
                assert_eq!(p.bounds_cf(),truth.as_ref().map(|s|[cf(&s[0]),cf(&s[1])]));
                if let Some(x)=truth {
                    feasible+=1;if x[0]!=zero().sub(&x[1]){asymmetric+=1;}
                    for w in p.endpoints.as_ref().unwrap(){check_path(w,&p,[&aa,&bb,&rr],1.,band);}
                }else{rejected+=1;assert_eq!(p.status(),"incompatible_reference_band");}
            }
        }
        assert!(feasible>50 && rejected>10 && asymmetric>20);
    }
}

#[path = "iv_reference_aperture_profile.rs"]
pub mod profile;

#[path = "iv_reference_aperture_design.rs"]
pub mod design;

// The general worst-section planner uses the full profile, not the equal-pin shortcut.
pub use profile::asymmetric;
