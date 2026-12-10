//! Sharp drift contrast for two acquired, weighted discrete aperture measures.
//!
//! The same unknown trace is Lipschitz between independently qualified equal
//! endpoint offsets. Each read is the mean of that trace over its declared
//! attained atoms. Equal timestamp centroids alone do not imply cancellation.
//! This does not turn an instrument setting or timestamp into a measured
//! aperture measure, nor does it bound any larger continuous integration law.

use crate::{iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf};
use std::collections::BTreeMap;

#[derive(Clone,Copy,Debug)]
pub struct ApertureTimeAtom {
    pub time_s: f64,
    /// Exact positive integer mass; normalized independently within each read.
    pub weight: u32,
}

#[derive(Clone,Debug)]
pub struct ApertureContrast {
    status: &'static str,
    bound: Option<Rat>,
    paths: Option<[Vec<[Rat;2]>;2]>,
}

impl ApertureContrast {
    pub fn status(&self)->&'static str {self.status}
    /// Exact directed [minimum, maximum] for the first mean minus the second.
    pub fn bounds_cf(&self)->Option<[Exact;2]> {
        self.bound.as_ref().map(|b|[cf(&Rat::from_i64(0).sub(b)),cf(b)])
    }
    /// Same order as the bounds. Each [time, zero] sequence is attained by
    /// linear interpolation; knots include both endpoints and every read atom.
    pub fn witness_paths_cf(&self)->Option<[Vec<[Exact;2]>;2]> {
        self.paths.as_ref().map(|p|std::array::from_fn(|j|p[j].iter()
            .map(|k|[cf(&k[0]),cf(&k[1])]).collect()))
    }
}

/// Take an exact shared start/end offset, attained atom masses and a fixed
/// independently certified hard rate. The two extremizing paths have the
/// same exact endpoints. Missing evidence gives no inferred zero.
pub fn aperture_drift_contrast(first:&[ApertureTimeAtom],second:&[ApertureTimeAtom],
    endpoint_times_s:[f64;2],same_endpoint_zero_v:f64,rate_v_per_s:Option<f64>,
    qualified:bool)->Result<ApertureContrast,String> {
    let hold=|status|ApertureContrast{status,bound:None,paths:None};
    let [a,b]=endpoint_times_s;
    if !a.is_finite() || !b.is_finite() || a>=b || !same_endpoint_zero_v.is_finite()
        || rate_v_per_s.map_or(false,|r|!r.is_finite()||r<0.)
        || [first,second].iter().any(|atoms|atoms.is_empty()||atoms.len()>64)
    {
        return Err("need two ordered finite endpoint times, common finite zero, optional nonnegative finite rate, and 1..64 atoms per aperture".into());
    }
    let n=Rat::from_i64;
    let f=Rat::from_f64;
    let z=n(0);
    let center=f(same_endpoint_zero_v);
    let mut mass=BTreeMap::from([(f(a),z.clone()),(f(b),z.clone())]);
    for (atoms,sign) in [(first,1_i64),(second,-1_i64)] {
        let total:i64=atoms.iter().map(|x|i64::from(x.weight)).sum();
        for x in atoms {
            if !x.time_s.is_finite() || x.time_s<a || x.time_s>b || x.weight==0 {
                return Err("every aperture atom must be attained within the closed endpoint span and have positive mass".into());
            }
            let m=mass.entry(f(x.time_s)).or_insert_with(||z.clone());
            *m=m.add(&n(sign*i64::from(x.weight)).div(&n(total)));
        }
    }
    if !qualified {return Ok(hold("unqualified_aperture_drift"));}
    let Some(rate)=rate_v_per_s else {return Ok(hold("missing_drift_rate"));};
    let rate=f(rate);

    // Summation by parts: the directed mean difference is c·d, where
    // c_j is the signed mass strictly to the right of increment d_j.
    // With d_j∈[-cap_j,+cap_j] and sum d_j=0, begin at all lower bounds.
    // Fill total cap from largest c_j first. This maximizes the objective
    // by the usual exchange argument, including ties. Sign reflection
    // yields the reversed extremum because the endpoint offsets agree.
    let points:Vec<_>=mass.into_iter().collect();
    let mut tail=z.clone();
    let mut pieces=Vec::with_capacity(points.len()-1);
    for i in (0..points.len()-1).rev() {
        tail=tail.add(&points[i+1].1);
        let cap=rate.mul(&points[i+1].0.sub(&points[i].0));
        pieces.push((i,tail.clone(),cap));
    }
    pieces.sort_by(|a,b|b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut remaining=rate.mul(&points.last().expect("has endpoints").0.sub(&points[0].0));
    let mut inc=vec![z.clone();pieces.len()];
    let mut value=z.clone();
    for (i,c,cap) in pieces {
        let step=remaining.clone().min(cap.add(&cap));
        remaining=remaining.sub(&step);
        inc[i]=step.sub(&cap);
        value=value.add(&c.mul(&inc[i]));
    }
    debug_assert_eq!(remaining,z);
    let mut running=z.clone();
    let (mut lower,mut upper)=(Vec::new(),Vec::new());
    for (i,(time,_)) in points.into_iter().enumerate() {
        lower.push([time.clone(),center.sub(&running)]);
        upper.push([time,center.add(&running)]);
        if let Some(d)=inc.get(i) {running=running.add(d);}
    }
    debug_assert_eq!(running,z);
    debug_assert!(value>=z);
    Ok(ApertureContrast{status:"issued",bound:Some(value),paths:Some([lower,upper])})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn atoms(x:&[(f64,u32)])->Vec<ApertureTimeAtom>{
        x.iter().map(|&(time_s,weight)|ApertureTimeAtom{time_s,weight}).collect()
    }
    fn fit(a:&[(f64,u32)],b:&[(f64,u32)],r:f64)->ApertureContrast{
        aperture_drift_contrast(&atoms(a),&atoms(b),[0.,1.],2.,Some(r),true).unwrap()
    }
    #[test]
    fn equal_centroids_can_have_nonzero_exact_drift_difference(){
        let f=Rat::from_f64;
        let out=fit(&[(0.5,1)],&[(0.,1),(1.,1)],0.25);
        assert_eq!(out.bound,Some(f(0.125)));
        assert_eq!(out.paths.unwrap(),[
            vec![[f(0.),f(2.)],[f(0.5),f(1.875)],[f(1.),f(2.)]],
            vec![[f(0.),f(2.)],[f(0.5),f(2.125)],[f(1.),f(2.)]]]);
        // Asymmetric weights require a fractional fill on the dominant
        // interval. The source's analytic dual yields 7/24, not 17/24.
        let asymmetric=fit(&[(0.875,1)],&[(0.,1),(0.25,2)],1.);
        assert_eq!(asymmetric.bound,Some(Rat::from_i64(7).div(&Rat::from_i64(24))));
        let nested=fit(&[(0.375,1),(0.625,1)],&[(0.25,1),(0.75,1)],1.);
        assert_eq!(nested.bound,Some(f(0.125)));
        let same=fit(&[(0.25,2),(0.75,2)],&[(0.75,1),(0.25,1)],4.);
        assert_eq!(same.bound,Some(f(0.)));
        let q=fit(&[(0.5,1),(0.5,1),(0.25,1)],&[(0.,1),(1.,1)],0.25);
        assert_eq!(q.bound.unwrap(),Rat::from_i64(5).div(&Rat::from_i64(48)));
    }

    #[test]
    fn greedy_matches_an_independent_exhaustive_grid_within_integer_capacities(){
        // With quarter-second knots and L=4, each edge cap is exactly 1.
        // Every LP vertex lies on this integer grid: sum increments = 0 and
        // at most one free increment. Exhaust all 3^4 bounded assignments.
        let n=Rat::from_i64;
        let times=[0.,0.25,0.5,0.75,1.];
        for a in 0..8_i64 {
            for b in 0..8_i64 {
                let weights=|j:i64|[1,(j&1)+1,(j>>1&1)+1,(j>>2&1)+1,1];
                let (aw,bw)=(weights(a),weights(b));
                let observations=|w:[i64;5]|std::array::from_fn::<_,5,_>(|i|(times[i],w[i] as u32));
                let out=fit(&observations(aw),&observations(bw),4.);
                let difference=|x:[i64;5]|n((0..5).map(|k|aw[k]*x[k]).sum()).div(&n(aw.iter().sum()))
                    .sub(&n((0..5).map(|k|bw[k]*x[k]).sum()).div(&n(bw.iter().sum())));
                let mut best=n(0);
                for p in -1..=1 {
                    for q in -1..=1 {
                        for r in -1..=1 {
                            if (-1..=1).contains(&(p+q+r)){
                                best=best.max(difference([0,p,p+q,p+q+r,0]));
                            }
                        }
                    }
                }
                assert_eq!(out.bound,Some(best.clone()));
                for (j,path) in out.paths.unwrap().iter().enumerate() {
                    let total=|w:[i64;5]|(0..5).fold(n(0),|s,k|s.add(&n(w[k]).mul(&path[k][1])))
                        .div(&n(w.iter().sum()));
                    assert_eq!(total(aw).sub(&total(bw)),if j==0{n(0).sub(&best)}else{best.clone()});
                    assert!(path.windows(2).all(|e| e[0][1].sub(&e[1][1])<=n(1) && e[1][1].sub(&e[0][1])<=n(1)));
                }
            }
        }
    }

    #[test]
    fn bad_aperture_does_not_fall_back_to_average_time(){
        let q=atoms(&[(0.5,1)]);
        assert!(aperture_drift_contrast(&q,&atoms(&[(1.25,1)]),[0.,1.],0.,None,false).is_err());
        assert_eq!(aperture_drift_contrast(&q,&q,[0.,1.],0.,None,true).unwrap().status(),"missing_drift_rate");
        assert_eq!(aperture_drift_contrast(&q,&q,[0.,1.],0.,Some(1.),false).unwrap().status(),"unqualified_aperture_drift");
        assert_eq!(fit(&[(0.5,1)],&[(0.,1),(1.,1)],0.).bound,Some(Rat::from_i64(0)));
    }
}

#[path = "iv_reference_aperture_drift.rs"]
pub mod reference;
