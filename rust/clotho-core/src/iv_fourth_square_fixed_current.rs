//! Predict a fourth square's *terminal voltage at a registered signed current*.
//!
//! Conditional model at fixed state and true signed density `J`: with common
//! lateral offset `delta`, `x=L+2*delta>0`, `I=J*x²` and
//! `V=H(J)+J*(R0*x²+Rsp*x)`. Any contact term proportional to `J` is in `H`.
//! This is quadratic in drawn side at the same J. The three Lagrange weights
//! are invariant to the common offset. For target `I*` and `z=1/(L*+2*delta)`,
//! the training addresses are `I_i=I*(1+(L_i-L*)*z)^2`, not `I* L_i²/L*²`.
//! Every address and contribution at a candidate z uses that SAME z.
//!
//! Inputs must be three frozen, single-valued inverse sweeps of the same branch,
//! state and voltage plane; the offset band and target current must be fixed
//! independently of held voltage. A true knot is always usable; only explicitly
//! authorized consecutive edges may be interpolated (linearly in signed current).
//! No extrapolation, clipping, zero fill, automatic branch selection or gap fill.
//! A shared nonlinear lead not removed from the voltage plane can violate this
//! model. No new device, material transfer, validation or mechanism is implied.
//! Each call is marginal at ONE fixed current. Independent calls don't prove
//! common-offset compatibility of a held *curve*.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater};

/// One fixed, ordered branch; all side lengths and offsets use the same units.
#[derive(Clone, Debug, PartialEq)]
pub struct InverseSweep {
    pub side: f64,
    pub current_a: Vec<f64>,
    pub voltage_v: Vec<f64>,
    /// N−1 flags in the supplied acquisition order. `false` marks an open gap;
    /// both adjacent measured knots remain usable. Ascending or descending OK.
    pub interpolate: Vec<bool>,
}

/// Whether *all*, only *some*, or *no* registered offsets have all three reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedCurrentStatus { Complete, Partial, NoSupport }

/// One connected component of the supported voltage image. Every bracket is
/// tight and directed; `None` on one side denotes binary64 overflow there.
/// True endpoint attainment refers to the exact value, not its display bracket.
#[derive(Clone, Debug, PartialEq)]
pub struct VoltageSupport {
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
    pub lower_attained: bool,
    pub upper_attained: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FixedCurrentForecast {
    pub status: FixedCurrentStatus,
    pub voltage_v: Vec<VoltageSupport>,
    exact: Vec<(Quad, Quad)>,
    complete: bool,
}

impl FixedCurrentForecast {
    /// A hit has a common-offset witness for this ONE current. A miss is false
    /// only if offset coverage is complete; uncovered offsets may supply a hit.
    pub fn accepts_held_band(&self, band: [f64; 2]) -> Result<Option<bool>, String> {
        if !band.iter().all(|s| s.is_finite()) || band[0] > band[1] {
            return Err("held voltage band must be finite and ordered".into());
        }
        let lo = scalar(Rat::from_f64(band[0]));
        let hi = scalar(Rat::from_f64(band[1]));
        if self.exact.iter().any(|(a,b)| a <= &hi && b >= &lo) { Ok(Some(true)) }
        else if self.complete { Ok(Some(false)) } else { Ok(None) }
    }
}

fn n(a: i64) -> Rat { Rat::from_i64(a) }
fn scalar(x: Rat) -> Quad { QuadField::new(n(0)).expect("zero is nonnegative").rational(x) }

struct Prepared {
    x: Vec<Rat>, v: Vec<Rat>, ok: Vec<bool>, d: Rat, w: Rat,
}
impl Prepared {
    fn from(s: &InverseSweep, d: Rat, w: Rat) -> Result<Self,String> {
        if s.current_a.is_empty() || s.current_a.len()!=s.voltage_v.len()
            || s.interpolate.len()!=s.current_a.len()-1 {
            return Err("expected N>0 current and voltage knots, and N-1 interpolation flags".into());
        }
        if !s.current_a.iter().chain(&s.voltage_v).all(|v| v.is_finite()) {
            return Err("every current and voltage knot must be finite".into());
        }
        let mut x: Vec<_> = s.current_a.iter().copied().map(Rat::from_f64).collect();
        let mut v: Vec<_> = s.voltage_v.iter().copied().map(Rat::from_f64).collect();
        let mut ok=s.interpolate.clone();
        if x.len()>1 && x[0]>x[1] { x.reverse(); v.reverse(); ok.reverse(); }
        if x.windows(2).any(|p| p[0]>=p[1]) {
            return Err("inverse sweep currents must be strictly monotone on one branch".into());
        }
        Ok(Self {x,v,ok,d,w})
    }
    fn index(&self, i: &Quad) -> Result<usize,usize> {
        self.x.binary_search_by(|v| i.rational_like(v.clone()).cmp(i))
    }
    fn address(&self, z: &Quad, target: &Rat) -> Quad {
        let u=z.mul(&z.rational_like(self.d.clone())).add(&z.rational_like(n(1)));
        u.mul(&u).mul(&z.rational_like(target.clone()))
    }
    fn address_rat(&self, z: &Rat, target: &Rat) -> Rat {
        let u=n(1).add(&self.d.mul(z)); u.mul(&u).mul(target)
    }
    fn slope(&self, k: usize) -> Rat {
        self.v[k+1].sub(&self.v[k]).div(&self.x[k+1].sub(&self.x[k]))
    }
    fn read(&self, i: &Quad) -> Option<Quad> {
        match self.index(i) {
            Ok(k)=>Some(i.rational_like(self.v[k].clone())),
            Err(k) if k>0 && self.ok.get(k-1)==Some(&true)=>{
                let k=k-1;
                Some(i.sub(&i.rational_like(self.x[k].clone())).mul(&i.rational_like(self.slope(k)))
                     .add(&i.rational_like(self.v[k].clone())))
            }
            _=>None,
        }
    }
    /// Segment immediately to the right of z in addressing order. All roots
    /// have already split the global z band, so no segment can change inside.
    fn right_edge(&self, i: &Quad, increasing: bool) -> Option<usize> {
        let k=match self.index(i) {
            Ok(k) if increasing=>Some(k), Ok(k)|Err(k)=>k.checked_sub(1),
        }?;
        (self.ok.get(k)==Some(&true)).then_some(k)
    }
    fn knots_in(&self, target: &Rat, lo: &Rat, hi: &Rat, cuts: &mut Vec<Quad>) -> Result<(),String> {
        let a=self.address_rat(lo,target);
        let b=self.address_rat(hi,target);
        let (a,b)=if a<=b {(a,b)} else {(b,a)};
        // Positive effective sides guarantee only the positive root qualifies,
        // and I cannot change sign within the registered z band.
        let inv=n(1).div(&self.d);
        let start=self.x.partition_point(|x| x < &a);
        for x in self.x[start..].iter().take_while(|x| *x <= &b) {
            let q=x.div(target);
            let field=QuadField::new(q)?;
            cuts.push(field.element(n(0).sub(&inv),inv.clone()));
        }
        Ok(())
    }
}

fn end_result(mut pieces: Vec<(Quad,Quad)>, complete: bool) -> FixedCurrentForecast {
    pieces.sort_by(|a,b| a.0.cmp(&b.0).then_with(||a.1.cmp(&b.1)));
    let mut exact: Vec<(Quad,Quad)>=Vec::new();
    for (lo,hi) in pieces {
        if let Some(last)=exact.last_mut() {
            if lo <= last.1 { if hi>last.1 { last.1=hi; } continue; }
        }
        exact.push((lo,hi));
    }
    let status=if exact.is_empty(){FixedCurrentStatus::NoSupport}
        else if complete {FixedCurrentStatus::Complete} else {FixedCurrentStatus::Partial};
    let voltage_v=exact.iter().map(|(a,b)| VoltageSupport {
        lower:a.bracket(),upper:b.bracket(),lower_attained:true,upper_attained:true,
    }).collect();
    FixedCurrentForecast {status, voltage_v, exact, complete:status==FixedCurrentStatus::Complete}
}

fn value(p: &[Rat;3], z: &Quad) -> Quad {
    z.rational_like(p[2].clone()).mul(z).add(&z.rational_like(p[1].clone()))
        .mul(z).add(&z.rational_like(p[0].clone()))
}

/// Issue a label-free marginal voltage forecast at actual signed `held_current_a`.
/// Exactly encoded binary64 inputs are finite contract values; this routine
/// does not estimate a fabrication tolerance, infer branch identity, or model
/// measurement noise. Intrinsic, spreading and lead terms are not identified.
pub fn forecast_fourth_square_fixed_current(
    sweeps:&[InverseSweep;3], held_side:f64, held_current_a:f64, delta:[f64;2],
) -> Result<FixedCurrentForecast,String> {
    if !held_current_a.is_finite() || !delta.iter().all(|x| x.is_finite()) || delta[0]>delta[1] {
        return Err("need a finite signed registered current and finite ordered offset band".into());
    }
    let sides=[sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    if !sides.iter().all(|x| x.is_finite() && *x>0.) {
        return Err("all four nominal square sides must be finite and positive".into());
    }
    let l=sides.map(Rat::from_f64);
    let d0=Rat::from_f64(delta[0]).mul(&n(2));
    let d1=Rat::from_f64(delta[1]).mul(&n(2));
    for k in 0..4 {
        if l[..k].contains(&l[k]) { return Err("four distinct square sides required".into()); }
        if l[k].add(&d0).sign()!=Greater { return Err("effective side must stay positive on the entire offset band".into()); }
    }
    let lo=n(1).div(&l[3].add(&d1)); let hi=n(1).div(&l[3].add(&d0));
    let mut arms=Vec::with_capacity(3);
    for i in 0..3 {
        let mut w=n(1);
        for k in (0..3).filter(|k| *k!=i) { w=w.mul(&l[3].sub(&l[k])).div(&l[i].sub(&l[k])); }
        arms.push(Prepared::from(&sweeps[i],l[i].sub(&l[3]),w)?);
    }
    let target=Rat::from_f64(held_current_a);
    if target.sign()==Equal {
        let zero=scalar(n(0));
        let mut observed=None;
        let mut all=true;
        for arm in &arms {
            if let Some(read)=arm.read(&zero) {
                if observed.as_ref().is_some_and(|v| *v!=read) {
                    return Err("incompatible zero-current voltages on the stipulated common branch".into());
                }
                observed=Some(read);
            } else { all=false; }
        }
        if all { if let Some(v)=observed {return Ok(end_result(vec![(v.clone(),v)],true));} }
        return Ok(end_result(Vec::new(),false));
    }
    let mut cuts=vec![scalar(lo.clone()),scalar(hi.clone())];
    for arm in &arms {arm.knots_in(&target,&lo,&hi,&mut cuts)?;}
    cuts.sort(); cuts.dedup();
    let mut pieces=Vec::new(); let mut all=true;
    for (j,z) in cuts.iter().enumerate() {
        let mut point=Some(scalar(n(0)));
        let mut poly=Some([n(0),n(0),n(0)]);
        for arm in &arms {
            let address=arm.address(z,&target);
            point=point.and_then(|v| arm.read(&address).map(|r|v.add(&r.mul(&r.rational_like(arm.w.clone())))));
            if j+1<cuts.len() {
                poly=poly.and_then(|mut p| {
                    let k=arm.right_edge(&address,target.sign()==arm.d.sign())?;
                    let m=arm.slope(k);
                    let wm=arm.w.mul(&m).mul(&target);
                    p[0]=p[0].add(&arm.w.mul(&arm.v[k].sub(&m.mul(&arm.x[k])))).add(&wm);
                    let wd=wm.mul(&arm.d);
                    p[1]=p[1].add(&wd.mul(&n(2)));
                    p[2]=p[2].add(&wd.mul(&arm.d));
                    Some(p)
                });
            }
        }
        match point { Some(v)=>pieces.push((v.clone(),v)), None=>all=false }
        if let Some(next)=cuts.get(j+1) {
            if let Some(p)=poly {
                // All selected interpolation edges are closed and continuous,
                // so BOTH endpoint values are actually attained. A legal knot
                // between two forbidden edges is handled by the point above.
                let a=value(&p,z); let b=value(&p,next);
                let (mut low,mut high)=if a<=b {(a,b)} else {(b,a)};
                if p[2].sign()!=Equal {
                    let stat=scalar(n(0).sub(&p[1]).div(&p[2].mul(&n(2))));
                    if z<&stat && &stat<next {
                        let v=value(&p,&stat);
                        if v<low { low=v; } else if v>high { high=v; }
                    }
                }
                pieces.push((low,high));
            } else { all=false; }
        }
    }
    Ok(end_result(pieces,all))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn branch(side:f64,x:&[f64],v:&[f64],edges:&[bool])->InverseSweep {
        InverseSweep { side, current_a:x.to_vec(),voltage_v:v.to_vec(),interpolate:edges.to_vec() }
    }
    fn line(side:f64,slope:f64)->InverseSweep { branch(side,&[-4.,4.],&[-4.*slope,4.*slope],&[true]) }
    fn run(s:&[InverseSweep;3],i:f64,d:[f64;2])->FixedCurrentForecast {
        forecast_fourth_square_fixed_current(s,3.,i,d).unwrap()
    }
    fn bounds(q:&FixedCurrentForecast)->Vec<([Option<f64>;2],[Option<f64>;2])>{
        q.voltage_v.iter().map(|s|(s.lower,s.upper)).collect()
    }
    fn singleton(v:f64)->([Option<f64>;2],[Option<f64>;2]){([Some(v);2],[Some(v);2])}

    #[test]
    fn fixed_offset_signed_matched_density_law_replays_and_reorders() {
        let lengths=[1.,2.,4.];
        for i in [-2.,-1.,0.5,1.,2.] { for r0 in [0.,0.5,2.] { for rsp in [0.,0.25,1.5] {
            let j=i/16.;
            let s=lengths.map(|l|{ let u=l+1.;
                branch(l,&[j*u*u],&[0.875+j*(r0*u*u+rsp*u)],&[]) });
            let y=0.875+j*(16.*r0+4.*rsp);
            let q=run(&s,i,[0.5,0.5]);
            assert_eq!(q.status, FixedCurrentStatus::Complete);
            assert_eq!(bounds(&q),vec![singleton(y)]);
            assert_eq!(q.accepts_held_band([y,y]),Ok(Some(true)));
            assert_eq!(q,run(&[s[2].clone(),s[0].clone(),s[1].clone()],i,[0.5,0.5]));
        }}}
    }

    #[test]
    fn interior_quadratic_extremum_not_endpoint_only_and_signed_reflection() {
        // Widths 1,2,4 --> held 3 gives weights (-1/3,1,1/3).
        // v_i=(0,1,2)*I_i => H=(5−2z+5z²)/3, min 8/5 at z=1/5.
        let s=[line(1.,0.),line(2.,1.),line(4.,2.)];
        let lo=n(8).div(&n(5)).bracket();
        let hi=n(77).div(&n(48)).bracket(); // z=1/4 dominates z=1/6
        let q=run(&s,1.,[0.5,1.5]);
        assert_eq!(q.status,FixedCurrentStatus::Complete);
        assert_eq!(bounds(&q),vec![(lo,hi)]);
        assert_eq!(q.accepts_held_band([lo[0].unwrap();2]),Ok(Some(false)));
        assert_eq!(q.accepts_held_band([lo[1].unwrap();2]),Ok(Some(true)));
        let qn=run(&s,-1.,[0.5,1.5]);
        assert_eq!(bounds(&qn),vec![(n(-77).div(&n(48)).bracket(),n(-8).div(&n(5)).bracket())]);
    }

    #[test]
    fn missing_segments_preserve_two_isolated_points_and_no_false_exclusion() {
        let a=line(1.,0.); let b=line(2.,0.);
        let c=branch(4.,&[81./64.,25./16.],&[0.,3.],&[false]);
        let q=run(&[a.clone(),b.clone(),c],1.,[0.5,2.5]);
        assert_eq!(q.status,FixedCurrentStatus::Partial);
        assert_eq!(bounds(&q),vec![singleton(0.),singleton(1.)]);
        assert_eq!(q.accepts_held_band([0.5,0.5]),Ok(None));
        assert_eq!(q.accepts_held_band([1.,1.]),Ok(Some(true)));
        let c=branch(4.,&[25./16.,81./64.],&[3.,0.],&[true]);
        let full=run(&[a,b,c],1.,[0.5,2.5]);
        assert_eq!(full.status,FixedCurrentStatus::Complete);
        assert_eq!(bounds(&full),vec![([Some(0.);2],[Some(1.);2])]);
        assert_eq!(full.accepts_held_band([0.5,0.5]),Ok(Some(true)));
    }

    #[test]
    fn unrelated_irrational_breaks_do_not_widen_exact_witness() {
        // Third arm's single legal knot at z=sqrt(3/2)-1. First arm
        // supplies V=(1-2z)^2 at that z; its *own* interior split is at
        // z=(1-sqrt(1/2))/2, in a different real quadratic field.
        let s=[branch(1.,&[0.,0.5,1.],&[0.,-1.5,-3.],&[true,true]),
            line(2.,0.),branch(4.,&[1.5],&[0.],&[])];
        let q=run(&s,1.,[0.5,2.5]);
        let expected=QuadField::new(n(3).div(&n(2))).unwrap().element(n(15),n(-12));
        let bd=expected.bracket();
        assert_ne!(bd[0],bd[1]);
        assert_eq!(q.status,FixedCurrentStatus::Partial);
        assert_eq!(bounds(&q),vec![(bd,bd)]);
        assert_eq!(q.accepts_held_band([bd[0].unwrap(),bd[1].unwrap()]),Ok(Some(true)));
        for v in bd.iter().flatten(){ assert_eq!(q.accepts_held_band([*v,*v]),Ok(None)); }
    }

    #[test]
    fn individual_arms_have_witnesses_but_no_common_offset() {
        let s=[branch(1.,&[9./16.],&[10.],&[]),line(2.,0.),branch(4.,&[25./16.],&[-2.],&[])];
        let q=run(&s,1.,[0.5,2.5]);
        assert_eq!(q.status,FixedCurrentStatus::NoSupport);
        assert!(q.voltage_v.is_empty());
        assert_eq!(q.accepts_held_band([-100.,100.]),Ok(None));
    }

    #[test]
    fn zero_no_division_or_gap_filling_and_rejects_conflicting_zero_reads() {
        let at=|l| branch(l,&[0.],&[-2.],&[]);
        let mut s=[at(1.),branch(2.,&[-1.,1.],&[-3.,-1.],&[true]),at(4.)];
        let q=run(&s,-0.,[0.,9.]);
        assert_eq!(q.status,FixedCurrentStatus::Complete);
        assert_eq!(bounds(&q),vec![singleton(-2.)]);
        s[1].interpolate[0]=false;
        assert_eq!(run(&s,0.,[0.,9.]).status,FixedCurrentStatus::NoSupport);
        s[2].voltage_v[0]=-3.;
        assert!(forecast_fourth_square_fixed_current(&s,3.,0.,[0.,9.]).is_err());
    }

    #[test]
    fn nonlinear_inverse_changes_slope_only_on_registered_edges() {
        let a=line(1.,0.); let b=line(2.,0.);
        let mut c=branch(4.,&[81./64.,11./8.,1.5,25./16.],&[0.,3.,-3.,-6.],&[true,false,true]);
        let q=run(&[a.clone(),b.clone(),c.clone()],1.,[0.5,2.5]);
        assert_eq!(q.status,FixedCurrentStatus::Partial);
        assert_eq!(bounds(&q),vec![([Some(-2.);2],[Some(-1.);2]),([Some(0.);2],[Some(1.);2])]);
        c.current_a.reverse(); c.voltage_v.reverse(); c.interpolate.reverse();
        assert_eq!(q,run(&[a,b,c],1.,[0.5,2.5]));
    }

    #[test]
    fn excludes_band_beyond_float_max_without_panicking_or_filling() {
        let m=f64::MAX/2.;
        let s=[line(1.,0.),branch(2.,&[0.,1.],&[-m,-m],&[true]),branch(4.,&[0.,1.],&[m,m],&[true])];
        let q=forecast_fourth_square_fixed_current(&s,5.,1.,[0.,0.]).unwrap();
        assert_eq!(q.status,FixedCurrentStatus::Complete);
        assert_eq!(q.voltage_v[0].lower,[Some(f64::MAX),None]);
        assert_eq!(q.accepts_held_band([f64::MAX;2]),Ok(Some(false)));
    }

    #[test]
    fn contract_rejects_malformed_branches_and_bad_geometry_without_reordering_shape() {
        let s=[line(1.,0.),line(2.,1.),line(4.,2.)];
        for (l,i,d) in [(2.,1.,[0.,0.]),(0.,1.,[0.,0.]),(3.,f64::NAN,[0.,0.]),
                         (3.,1.,[-0.5,0.]),(3.,1.,[1.,0.]),(3.,1.,[0.,f64::INFINITY])] {
            assert!(forecast_fourth_square_fixed_current(&s,l,i,d).is_err());
        }
        for bad in [branch(1.,&[],&[],&[]),branch(1.,&[0.,0.],&[0.,0.],&[false]),
                    branch(1.,&[0.,2.,1.],&[0.,1.,2.],&[true,true]),
                    branch(1.,&[0.,1.],&[0.],&[true]),branch(1.,&[0.,1.],&[0.,1.],&[]),
                    branch(1.,&[0.],&[f64::INFINITY],&[])] {
            assert!(forecast_fourth_square_fixed_current(&[bad,s[1].clone(),s[2].clone()],3.,1.,[0.,0.]).is_err());
        }
        let q=run(&s,1.,[0.,0.]); assert!(q.accepts_held_band([1.,0.]).is_err());
        assert!(q.accepts_held_band([f64::NAN,0.]).is_err());
    }
}

#[path = "iv_fourth_square_fixed_current_joint.rs"]
pub mod joint;
