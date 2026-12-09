//! Complex **measured-port** prediction at one registered frequency and branch.
//! For one fixed fixture with an independently qualified finite SHORT S and
//! a nondegenerate fractional-linear map M(Y) having M(infinity)=S,
//! P=1/(S-M) is affine in Y. If P(L) is quadratic in drawn side, three
//! physical sizes predict P at any fourth via real Lagrange weights. The
//! admittance scale, full fixture calibration and intrinsic dielectric
//! response are not identified here. This also applies as a conditional
//! transfer law directly in P, not as proof of an area mechanism.
//!
//! Three independent, closed, complex source measurement disks map to exact
//! P disks only when each excludes S. Their weighted Minkowski sum is a sharp
//! disk; mapping it back can give a disk, a half-plane, an exterior, or just
//! the point at infinity. Unknown shared SHORT uncertainty must *not* be
//! inserted separately into the source disks. Separate calls at different
//! frequencies do not enforce a common physical nuisance across the spectrum.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// A closed source disk in the original measured complex plane.
#[derive(Clone, Copy, Debug)]
pub struct ShortDisk {
    /// [real, imaginary] in a single consistent port-observable unit.
    pub center: [f64; 2],
    pub radius: f64,
}

/// Exact rational scalar rendered as its two adjacent binary64 numbers;
/// None denotes outward overflow on that side only.
pub type ShortScalar = [Option<f64>; 2];

#[derive(Clone, Debug)]
pub struct ShortCircle {
    pub center_re: ShortScalar,
    pub center_im: ShortScalar,
    pub radius: ShortScalar,
}

#[derive(Clone, Debug)]
pub struct ShortHalfPlane {
    /// normal_re * Re(M) + normal_im * Im(M) >= lower_dot.
    pub normal_re: ShortScalar,
    pub normal_im: ShortScalar,
    pub lower_dot: ShortScalar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortSpectrumStatus {
    Issued, Unqualified, SourceAtShort, SourceTouchesShort, SourceContainsShort,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortTargetStatus {
    /// All finite values in the closed measured circle; no pole.
    Bounded,
    /// A pole is possible; finite values form a closed half-plane.
    BoundaryPole,
    /// A pole is possible; finite values lie outside the open circle.
    InteriorPole,
    /// The transformed predictor is exactly zero; no finite measured value.
    OnlyPole,
}

#[derive(Clone, Debug)]
pub struct ShortSpectrumPoint {
    pub held_side: f64,
    pub status: ShortTargetStatus,
    pub transformed_disk: ShortCircle,
    pub measured_circle: Option<ShortCircle>,
    pub measured_half_plane: Option<ShortHalfPlane>,
}

#[derive(Clone, Debug)]
struct C(Rat, Rat);
fn q(n: i64) -> Rat { Rat::from_i64(n) }
fn abs(r: &Rat) -> Rat { if r.sign()==Ordering::Less { q(0).sub(r) } else { r.clone() } }
fn sq(r: &Rat) -> Rat { r.mul(r) }

impl C {
    fn zero() -> Self { Self(q(0),q(0)) }
    fn parse(z: [f64;2]) -> Result<Self, String> {
        if !z.iter().all(|s|s.is_finite()) {return Err("real and imaginary values must be finite".into());}
        Ok(Self(Rat::from_f64(z[0]),Rat::from_f64(z[1])))
    }
    fn plus(&self,z:&Self)->Self { Self(self.0.add(&z.0),self.1.add(&z.1)) }
    fn minus(&self,z:&Self)->Self { Self(self.0.sub(&z.0),self.1.sub(&z.1)) }
    fn scale(&self,r:&Rat)->Self { Self(self.0.mul(r),self.1.mul(r)) }
    fn conj(&self)->Self { Self(self.0.clone(),q(0).sub(&self.1)) }
    fn dot(&self,z:&Self)->Rat { self.0.mul(&z.0).add(&self.1.mul(&z.1)) }
    fn norm2(&self)->Rat { self.dot(self) }
    fn inv(&self)->Option<Self> {
        let n=self.norm2();
        if n.sign()==Ordering::Equal {None} else {Some(self.conj().scale(&q(1).div(&n)))}
    }
}

#[derive(Clone, Debug)]
struct Disk { c:C, r:Rat }

impl Disk {
    fn parse(d: ShortDisk)->Result<Self,String> {
        if !d.radius.is_finite() || d.radius<0. {return Err("disk radius must be finite and nonnegative".into());}
        Ok(Self {c:C::parse(d.center)?,r:Rat::from_f64(d.radius)})
    }
    fn circle(&self)->ShortCircle {
        ShortCircle {center_re:self.c.0.bracket(),center_im:self.c.1.bracket(),radius:self.r.bracket()}
    }
    fn scale(&self,w:&Rat)->Self { Self{c:self.c.scale(w),r:self.r.mul(&abs(w))} }
    fn has(&self,z:&C)->bool { z.minus(&self.c).norm2()<=sq(&self.r) }
}

#[derive(Clone, Debug)]
struct Frozen {
    l:[Rat;3],
    src:[Disk;3],
    short:C,
    targets:Vec<Disk>,
}

#[derive(Clone, Debug)]
pub struct ShortSpectrumForecast {
    pub status:ShortSpectrumStatus,
    pub points:Vec<ShortSpectrumPoint>,
    held:Vec<Rat>,
    frozen:Option<Frozen>,
}

/// Nonempty three-closed-disk intersection over Q(i) centers and Q radii.
/// If no center witnesses it, some two distinct boundaries intersect inside
/// the third disk. Identical boundaries need no special candidate beyond the
/// centers and their intersections with any remaining distinct boundary.
fn three_intersect(d:&[Disk;3])->bool {
    if d.iter().any(|a|d.iter().all(|b|b.has(&a.c))) {return true;}
    for (i,j,k) in [(0,1,2),(0,2,1),(1,2,0)] {
        let (a,b,c)=(&d[i],&d[j],&d[k]);
        let u=b.c.minus(&a.c);
        let d2=u.norm2();
        if d2.sign()==Ordering::Equal || d2>sq(&a.r.add(&b.r)) || d2<sq(&a.r.sub(&b.r)) {continue;}
        // Intersection points base +/- sqrt(s2)*rot90(u).  Do not construct
        // rounded roots: checking the closer of the two to the third center
        // reduces to one sign check and a comparison of rational squares.
        let t=sq(&a.r).sub(&sq(&b.r)).add(&d2).div(&q(2).mul(&d2));
        let s2=sq(&a.r).div(&d2).sub(&sq(&t));
        let base=a.c.plus(&u.scale(&t)).minus(&c.c);
        let diff=base.norm2().add(&s2.mul(&d2)).sub(&sq(&c.r));
        if diff.sign()!=Ordering::Greater {return true;}
        let rot=C(q(0).sub(&u.1),u.0.clone());
        if sq(&diff)<=q(4).mul(&s2).mul(&sq(&base.dot(&rot))) {return true;}
    }
    false
}

impl ShortSpectrumForecast {
    /// Exact finite-port singleton score. The measured value S itself is not
    /// attained by any finite frozen P; this is distinct from the P=0 pole.
    pub fn score_held(&self,slot:usize,measured:[f64;2])->Result<Option<bool>,String> {
        if slot>=self.held.len() {return Err("unregistered held slot".into());}
        let value=C::parse(measured)?;
        let Some(f)=&self.frozen else {return Ok(None)};
        let Some(p)=f.short.minus(&value).inv() else {return Ok(Some(false))};
        Ok(Some(f.targets[slot].has(&p)))
    }

    /// Exact feasibility of two held finite port observations under the
    /// **same three source realizations**. For exact target transformed points
    /// p,q at distinct sides a,b, every complex quadratic through them is
    /// line(L)+(L-a)(L-b)*T. Each frozen source disk therefore restricts
    /// the same T to a disk. Pairwise overlap alone is insufficient.
    pub fn score_pair(&self,a:usize,ma:[f64;2],b:usize,mb:[f64;2])->Result<Option<bool>,String> {
        if a==b || a>=self.held.len() || b>=self.held.len() {
            return Err("two distinct registered held slots are required".into());
        }
        let va=C::parse(ma)?; let vb=C::parse(mb)?;
        let Some(f)=&self.frozen else {return Ok(None)};
        let Some(pa)=f.short.minus(&va).inv() else {return Ok(Some(false))};
        let Some(pb)=f.short.minus(&vb).inv() else {return Ok(Some(false))};
        let (la,lb)=(&self.held[a],&self.held[b]);
        let v=pb.minus(&pa);
        let disks=std::array::from_fn(|i| {
            let ad=f.l[i].sub(la);
            let n=ad.mul(&f.l[i].sub(lb));
            let base=pa.plus(&v.scale(&ad.div(&lb.sub(la))));
            Disk{c:f.src[i].c.minus(&base),r:f.src[i].r.clone()}.scale(&q(1).div(&n))
        });
        Ok(Some(three_intersect(&disks)))
    }
}

/// Freeze one same-frequency prediction roster of 1..=96 *different* held
/// drawn sides. Positive source/held sides must be distinct. `qualified`
/// attests separately obtained exact same-plane SHORT, transferable path and
/// branch/state, quadratic P transfer and valid independent source disks.
/// Three training points alone cannot validate this transfer family.
/// Closed-disk source observations containing the SHORT abstain (unbounded
/// source inversion is not approximated by a bounded disk).
pub fn forecast_square_short_spectrum(
    train_sides:[f64;3], held_sides:&[f64], short:[f64;2], sources:[ShortDisk;3], qualified:bool,
)->Result<ShortSpectrumForecast,String> {
    if held_sides.is_empty() || held_sides.len()>96 {return Err("register 1..=96 held sides".into());}
    let mut sizes=train_sides.to_vec();
    sizes.extend_from_slice(held_sides);
    for (i,&x) in sizes.iter().enumerate() {
        if !x.is_finite() || x<=0. || sizes[..i].contains(&x) {return Err("all sides must be distinct, positive and finite".into());}
    }
    let s=C::parse(short)?;
    let [u,v,z]=sources.map(Disk::parse);
    let src=[u?,v?,z?];
    let held:Vec<_>=held_sides.iter().map(|&x|Rat::from_f64(x)).collect();
    let hold=|status|ShortSpectrumForecast{status,points:vec![],held:held.clone(),frozen:None};
    if !qualified {return Ok(hold(ShortSpectrumStatus::Unqualified));}
    let offsets: [C;3]=std::array::from_fn(|i|s.minus(&src[i].c));
    let den: [Rat;3]=std::array::from_fn(|i|offsets[i].norm2().sub(&sq(&src[i].r)));
    if (0..3).any(|i|den[i].sign()==Ordering::Equal && src[i].r.sign()==Ordering::Equal) {
        return Ok(hold(ShortSpectrumStatus::SourceAtShort));
    }
    if den.iter().any(|v|v.sign()==Ordering::Less) {return Ok(hold(ShortSpectrumStatus::SourceContainsShort));}
    if den.iter().any(|v|v.sign()==Ordering::Equal) {return Ok(hold(ShortSpectrumStatus::SourceTouchesShort));}
    let src:[Disk;3]=std::array::from_fn(|i|Disk{
        c:offsets[i].conj().scale(&q(1).div(&den[i])),r:src[i].r.div(&den[i]),
    });
    let l=train_sides.map(Rat::from_f64);
    let mut points=Vec::with_capacity(held.len());
    let mut targets=Vec::with_capacity(held.len());
    for (idx,h) in held.iter().enumerate() {
        let mut p=Disk{c:C::zero(),r:q(0)};
        for i in 0..3 {
            let (j,k)=((i+1)%3,(i+2)%3);
            let w=h.sub(&l[j]).mul(&h.sub(&l[k])).div(&l[i].sub(&l[j]).mul(&l[i].sub(&l[k])));
            let term=src[i].scale(&w);
            p.c=p.c.plus(&term.c);
            p.r=p.r.add(&term.r);
        }
        let delta=p.c.norm2().sub(&sq(&p.r));
        let status=match delta.sign() {
            Ordering::Greater=>ShortTargetStatus::Bounded,
            Ordering::Less=>ShortTargetStatus::InteriorPole,
            Ordering::Equal if p.r.sign()==Ordering::Equal=>ShortTargetStatus::OnlyPole,
            Ordering::Equal=>ShortTargetStatus::BoundaryPole,
        };
        let (measured_circle,measured_half_plane)=match status {
            ShortTargetStatus::Bounded|ShortTargetStatus::InteriorPole=>{
                let m=Disk{c:s.minus(&p.c.conj().scale(&q(1).div(&delta))),r:p.r.div(&abs(&delta))};
                (Some(m.circle()),None)
            }
            ShortTargetStatus::BoundaryPole=>{
                // 2 Re(c*(S-M)) >= 1 follows by multiplying by |S-M|².
                let normal=p.c.conj().scale(&q(-2));
                let lo=q(1).add(&normal.dot(&s));
                (None,Some(ShortHalfPlane{normal_re:normal.0.bracket(),normal_im:normal.1.bracket(),
                    lower_dot:lo.bracket()}))
            }
            ShortTargetStatus::OnlyPole=>(None,None),
        };
        points.push(ShortSpectrumPoint{held_side:held_sides[idx],status,
            transformed_disk:p.circle(),measured_circle,measured_half_plane});
        targets.push(p);
    }
    Ok(ShortSpectrumForecast{status:ShortSpectrumStatus::Issued,points,held,
        frozen:Some(Frozen{l,src,short:s,targets})})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scalar(x:f64)->ShortScalar{[Some(x);2]}
    fn raw(x:f64,y:f64,r:f64)->ShortDisk{ShortDisk{center:[x,y],radius:r}}
    fn disk(x:f64,y:f64,r:f64)->Disk{Disk::parse(raw(x,y,r)).unwrap()}
    fn real_case(rows:[ShortDisk;3])->ShortSpectrumForecast {
        forecast_square_short_spectrum([1.,2.,3.],&[4.],[0.,0.],rows,true).unwrap()
    }

    #[test]
    fn same_complex_fixture_predicts_exact_measured_ports_at_two_new_sizes() {
        // P=i L², S=1+2i, so M=1+i(2+L^-2); this only fixes measured units.
        let l=[1.,2.,4.];
        let measure=|x:f64|[1.,2.+1./(x*x)];
        let src=l.map(|x|ShortDisk{center:measure(x),radius:0.});
        for o in [[0,1,2],[0,2,1],[1,2,0],[2,0,1],[2,1,0],[1,0,2]] {
            let f=forecast_square_short_spectrum(o.map(|i|l[i]),&[8.,16.],[1.,2.],o.map(|i|src[i]),true).unwrap();
            assert_eq!(f.status,ShortSpectrumStatus::Issued);
            assert_eq!(f.points[0].status,ShortTargetStatus::Bounded);
            let c=f.points[1].measured_circle.as_ref().unwrap();
            assert_eq!(c.center_re,scalar(1.));
            assert_eq!(c.center_im,scalar(measure(16.)[1]));
            assert_eq!(c.radius,scalar(0.));
            assert_eq!(f.score_pair(1,measure(16.),0,measure(8.)).unwrap(),Some(true));
            assert_eq!(f.score_held(0,[1.,2.]).unwrap(),Some(false));
            assert_eq!(f.score_pair(0,[1.,2.],1,measure(16.)).unwrap(),Some(false));
            assert_eq!(f.score_pair(0,[1.,2.125],1,measure(16.)).unwrap(),Some(false));
        }
    }

    #[test]
    fn source_short_point_boundary_or_interior_do_not_get_a_bounded_inverse() {
        let safely=raw(-1.,0.,0.);
        for (bad,status) in [
            (raw(0.,0.,0.),ShortSpectrumStatus::SourceAtShort),
            (raw(0.,0.,0.125),ShortSpectrumStatus::SourceContainsShort),
            (raw(0.75,1.,1.25),ShortSpectrumStatus::SourceTouchesShort),
            (raw(0.75,1.,f64::from_bits(1.25_f64.to_bits()+1)),ShortSpectrumStatus::SourceContainsShort),
        ] {
            let f=real_case([safely,bad,safely]);
            assert_eq!(f.status,status);
            assert!(f.points.is_empty());
            assert_eq!(f.score_held(0,[1.,0.]).unwrap(),None);
        }
        let f=real_case([safely,raw(0.75,1.,f64::from_bits(1.25_f64.to_bits()-1)),safely]);
        assert_eq!(f.status,ShortSpectrumStatus::Issued);
    }

    #[test]
    fn tangent_transformed_disk_is_a_closed_measured_halfplane() {
        // Measured complex translation/rotation of a P disk tangent to zero.
        // Input short S=3+4i, P* center -i/2 radius 1/2. Finite Im(M)<=3.
        let f=forecast_square_short_spectrum([1.,2.,3.],&[4.],[3.,4.],
            [raw(3.,3.25,0.25),raw(3.,3.,0.),raw(3.,2.5,0.)],true).unwrap();
        let p=&f.points[0];
        assert_eq!(p.status,ShortTargetStatus::BoundaryPole);
        assert!(p.measured_circle.is_none());
        let hp=p.measured_half_plane.as_ref().unwrap();
        assert_eq!(hp.normal_re,scalar(0.));
        assert_eq!(hp.normal_im,scalar(-1.));
        assert_eq!(hp.lower_dot,scalar(-3.));
        for (m,y) in [([20.,3.],true),([-4.,-100.],true),([0.,3.125],false),([3.,4.],false)] {
            assert_eq!(f.score_held(0,m).unwrap(),Some(y));
        }
    }

    #[test]
    fn strict_pole_interior_uses_exterior_not_naive_unbounded_plane() {
        // From first raw disk P1 lies in center 1.5 radius .5. P*=P1-3+1.5,
        // hence |P*|<=.5 and the finite measured support is |M|>=2.
        let f=real_case([raw(-0.75,0.,0.25),raw(-1.,0.,0.),raw(-2.,0.,0.)]);
        let p=&f.points[0];
        assert_eq!(p.status,ShortTargetStatus::InteriorPole);
        let bound=p.measured_circle.as_ref().unwrap();
        assert_eq!(bound.center_re,scalar(0.));
        assert_eq!(bound.radius,scalar(2.));
        for (m,ok) in [([0.,2.],true),([2.,0.],true),([-1.5,0.],false),([0.,0.],false),
                       ([f64::MAX,0.],true)] {
            assert_eq!(f.score_held(0,m).unwrap(),Some(ok));
        }
    }

    #[test]
    fn point_pole_has_no_finite_member_and_bounded_disk_has_closed_boundary() {
        let f=real_case([raw(-1.,0.,0.),raw(-1.,0.,0.),raw(-1.5,0.,0.)]);
        assert_eq!(f.points[0].status,ShortTargetStatus::OnlyPole);
        assert!(f.points[0].measured_circle.is_none());
        assert_eq!(f.score_held(0,[f64::MAX,0.]).unwrap(),Some(false));
        let g=real_case([raw(-0.75,0.,0.25),raw(-1.,0.,0.),raw(-1.,0.,0.)]);
        let d=g.points[0].measured_circle.as_ref().unwrap();
        assert_eq!(g.points[0].status,ShortTargetStatus::Bounded);
        assert_eq!(d.center_re,scalar(-0.75));
        assert_eq!(d.radius,scalar(0.25));
        assert_eq!(g.score_held(0,[-0.75,0.25]).unwrap(),Some(true));
        assert_eq!(g.score_held(0,[-0.75,f64::from_bits(0.25_f64.to_bits()+1)]).unwrap(),Some(false));
    }

    #[test]
    fn closeness_of_roundtripped_measured_center_is_not_exact_feasibility() {
        let f=forecast_square_short_spectrum([1.,2.,4.],&[3.],[0.,0.],
            [raw(-1.,0.,0.),raw(-0.5,0.,0.),raw(-0.25,0.,0.)],true).unwrap();
        let [lo,hi]=f.points[0].measured_circle.as_ref().unwrap().center_re.map(Option::unwrap);
        assert!(lo<hi && hi<0.);
        for v in [lo,hi] {assert_eq!(f.score_held(0,[v,0.]).unwrap(),Some(false));}
    }

    #[test]
    fn exact_three_disk_helly_with_irrational_crossings_and_closed_tangency() {
        // Crossings of the first two radius-2 circles are (1,+/-sqrt(3)).
        let a=disk(0.,0.,2.);
        let b=disk(2.,0.,2.);
        assert!(three_intersect(&[a.clone(),b.clone(),disk(1.,3.,1.28125)]));
        assert!(!three_intersect(&[a,b,disk(1.,3.,1.25)]));
        let x=disk(10.,0.,1.);let y=disk(12.,0.,1.);
        assert!(three_intersect(&[x.clone(),y.clone(),disk(11.,1.,1.)]));
        assert!(!three_intersect(&[x.clone(),y.clone(),disk(11.,1.5,1.)]));
        assert!(three_intersect(&[x.clone(),x.clone(),disk(9.,0.,0.)]));
        assert!(!three_intersect(&[x.clone(),x,disk(8.875,0.,0.)]));
    }

    #[test]
    fn actual_frozen_source_disks_allow_both_marginals_but_no_one_quadratic() {
        let l=[2.,3.,6.];
        let ti=[(10.,0.),(11.875,0.),(10.9375,1.625)];
        // Desired transformed source disks: E_i=line(L_i)+(L_i-4)(L_i-5)D_i.
        // Invert to binary64 *measurement* disks; the negative has a wide
        // margin and neither the code nor test assumes those are exact E_i.
        let src=std::array::from_fn(|i|{
            let n: f64=(l[i]-4.)*(l[i]-5.);
            let cx=4.+4.*(l[i]-4.)+n*ti[i].0;
            let cy=n*ti[i].1;let rad=n.abs();
            let den=cx*cx+cy*cy-rad*rad;
            raw(-cx/den,cy/den,rad/den)
        });
        let f=forecast_square_short_spectrum(l,&[4.,5.],[0.,0.],src,true).unwrap();
        assert_eq!(f.score_held(0,[-0.25,0.]).unwrap(),Some(true));
        assert_eq!(f.score_held(1,[-0.125,0.]).unwrap(),Some(true));
        assert_eq!(f.score_pair(0,[-0.25,0.],1,[-0.125,0.]).unwrap(),Some(false));
    }

    #[test]
    fn registration_validation_and_scoring_fail_closed() {
        let d=[raw(1.,0.,0.);3];
        let run=|hs:&[f64],s,src,qualified|forecast_square_short_spectrum([1.,2.,3.],hs,s,src,qualified);
        let f=run(&[4.,5.],[0.,0.],d,false).unwrap();
        assert_eq!(f.status,ShortSpectrumStatus::Unqualified);
        assert_eq!(f.score_pair(0,[0.,0.],1,[1.,0.]).unwrap(),None);
        assert!(f.score_pair(0,[0.,0.],0,[0.,0.]).is_err());
        assert!(f.score_held(2,[0.,0.]).is_err());
        assert!(f.score_held(0,[f64::NAN,0.]).is_err());
        assert!(run(&[],[0.,0.],d,true).is_err());
        assert!(run(&[4.,4.],[0.,0.],d,true).is_err());
        assert!(run(&[2.],[0.,0.],d,true).is_err());
        assert!(run(&[4.],[f64::INFINITY,0.],d,true).is_err());
        assert!(run(&[4.],[0.,0.],[raw(1.,0.,-1.);3],false).is_err());
    }
}
