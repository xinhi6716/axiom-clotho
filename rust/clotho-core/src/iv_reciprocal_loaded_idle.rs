//! One live transfer plus the *actual* driven-port voltage disentangles an
//! unknown finite passive sense load from an unknown reciprocal mutual.
//!
//! Calibration consists of three open-boundary singleton conductances and
//! two tied-pair conductances, all from one unchanged locally linear
//! grounded three-port, independently of this loaded observation. In the
//! new event B is driven, C has an unknown passive shunt g >= 0 to the same
//! return, and the other terminal A must draw zero current. Use the signed
//! current entering the network at B, not a combined return current.
//!
//! Write b=Z_BB, c=Z_CC, t=Z_BC, P=V_B/I_B, Q=V_C/I_B. Since
//! I_C=-g V_C, Q=t/(1+c*g) and P=b-t*g*Q. Thus
//! t²-Q*t-c*(b-P)=0. Passivity selects t>=Q>=0. If Q>0 then
//! g=(t-Q)/(c*Q); Q=0 implies t=0 and P=b for ANY finite load.
//! Q=0 with P<b implies an ideal short or some other out-of-model path.
//! Recovering a real root alone does not prove a common passive network:
//! check positive definiteness and all signs of the grounded admittance.
//! No held response enters this calculation. A valid effective response
//! does not establish the device's physical wiring or measurement pedigree.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;

type Bracket = [Option<f64>; 2];
const PAIRS: [(usize,usize);3] = [(0,1),(0,2),(1,2)];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadedIdleRead {
    /// Indices A=0, B=1, C=2 in the caller's original order. The driven
    /// and sensed ports must form the missing calibration pair.
    pub drive: usize,
    pub sense: usize,
    pub drive_v: f64,
    pub sense_v: f64,
    pub drive_a: f64,
    /// Caller attests the third (neither driven nor sensed) port drew zero
    /// current. A false value is a HOLD, not a leakage correction.
    pub other_port_open: bool,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum LoadedIdleStatus {
    Projected,
    UnqualifiedOtherPort,
    IncompatiblePair,
    /// Known calibration pair has a nonrational lower root. No physical
    /// rejection follows from this arithmetic restriction.
    NonRationalKnownMutual,
    IncompatibleLoadedRead,
    NotPositiveDefinite,
    NonPassiveAdmittance,
}

#[derive(Clone,Debug,PartialEq)]
pub struct LoadedIdleForecast {
    pub status: LoadedIdleStatus,
    /// Missing pair index in AB/AC/BC order.
    pub missing_pair: usize,
    /// Tight binary64 display brackets for single exact numbers. An inner
    /// None is numerical overflow on that side, not a physical interval.
    pub mutual_ohm: Option<Bracket>,
    /// None on a projected forecast iff the coupling is zero: all finite
    /// sense shunts produce the same read. This is not zero load.
    pub sense_load_s: Option<Bracket>,
    pub missing_pair_s: Option<Bracket>,
    /// Predicted all-three-on, equal-voltage, *unloaded* conductance.
    pub triple_s: Option<Bracket>,
    exact_triple: Option<Quad>,
}

impl LoadedIdleForecast {
    /// Directly score the exact frozen value, not a rounded display endpoint.
    pub fn accepts_held_band(&self, band:[f64;2]) -> Result<Option<bool>,String> {
        let [lo,hi]=band;
        if !lo.is_finite() || !hi.is_finite() || lo<=0. || lo>hi {
            return Err("held ABC band must be finite, positive, and ordered".into());
        }
        Ok(self.exact_triple.as_ref().map(|x|
            x>=&x.rational_like(Rat::from_f64(lo)) && x<=&x.rational_like(Rat::from_f64(hi))))
    }
}

fn empty(status:LoadedIdleStatus,missing_pair:usize)->LoadedIdleForecast {
    LoadedIdleForecast {status,missing_pair,mutual_ohm:None,sense_load_s:None,
        missing_pair_s:None,triple_s:None,exact_triple:None}
}

fn slot(i:usize,j:usize)->usize { i+j-1 }

/// Infer a passive port response after adding an uncalibrated finite shunt
/// only at the sensed port, using all three measurements from the same event.
/// Calibration conductances in siemens. Numeric inputs mean exact binary64
/// points. `None` in pairs_s marks the only missing two-port measurement.
/// For measurement tolerances or a different equivalent circuit a point
/// reconstruction must not be interpreted as a physical confidence interval.
pub fn forecast_loaded_idle(
    singles_s:[f64;3], pairs_s:[Option<f64>;3], read:LoadedIdleRead,
)->Result<LoadedIdleForecast,String> {
    use LoadedIdleStatus::*;
    if singles_s.iter().chain(pairs_s.iter().flatten()).any(|x| !x.is_finite() || *x<=0.)
       || pairs_s.iter().filter(|v|v.is_none()).count()!=1 {
        return Err("expected three positive finite singleton and two pair conductances".into());
    }
    let missing=pairs_s.iter().position(Option::is_none).unwrap();
    let (di,si)=(read.drive,read.sense);
    if di>=3 || si>=3 || di==si || slot(di,si)!=missing {
        return Err("drive and sense must be the distinct ports of the missing pair".into());
    }
    if !read.drive_v.is_finite() || !read.sense_v.is_finite() || !read.drive_a.is_finite()
       || read.drive_a==0. {
        return Err("actual loaded voltages and nonzero source-branch current must be finite".into());
    }
    if !read.other_port_open {return Ok(empty(UnqualifiedOtherPort,missing));}
    let (zero,one,two)=(Rat::from_i64(0),Rat::from_i64(1),Rat::from_i64(2));
    let s=singles_s.map(Rat::from_f64);
    let pairs=pairs_s.map(|p|p.map(Rat::from_f64));
    for (&(i,j),p) in PAIRS.iter().zip(&pairs) {
        if let Some(g)=p {
            if g < &s[i] || g < &s[j] || g > &s[i].add(&s[j]) {
                return Ok(empty(IncompatiblePair,missing));
            }
        }
    }
    for (&(i,j),p) in PAIRS.iter().zip(&pairs) {
        if p.as_ref()==Some(&s[i]) && s[i]==s[j] {
            return Ok(empty(NotPositiveDefinite,missing));
        }
    }
    let diag=s.map(|v|one.div(&v));
    let ai=3-di-si;
    let ib=Rat::from_f64(read.drive_a);
    let p=Rat::from_f64(read.drive_v).div(&ib);
    let q=Rat::from_f64(read.sense_v).div(&ib);
    let delta=diag[di].sub(&p);
    // Positive input impedance is necessary for an SPD passive finite
    // completion. An idle passive node cannot exceed the driven voltage.
    if p<=zero || q<zero || q>p || delta<zero || (q==zero && delta!=zero) {
        return Ok(empty(IncompatibleLoadedRead,missing));
    }
    let disc=q.mul(&q).add(&Rat::from_i64(4).mul(&diag[si]).mul(&delta));
    let k=QuadField::new(disc)?;
    let half=one.div(&two);
    let t=k.element(q.mul(&half),half);
    let z=k.rational(zero);
    let [a,b,c]=[ai,di,si].map(|i|k.rational(diag[i].clone()));
    if t>b || t>c { return Ok(empty(IncompatibleLoadedRead,missing)); }
    let bbcc=b.mul(&c).sub(&t.mul(&t));
    if bbcc<=z {return Ok(empty(NotPositiveDefinite,missing));}

    let known=|j:usize|->Option<Quad> {
        let w=one.div(pairs[slot(ai,j)].as_ref()?);
        let rad=diag[ai].sub(&w).mul(&diag[j].sub(&w));
        Some(k.rational(w.sub(&rad.sqrt_exact()?)))
    };
    let (Some(d),Some(e))=(known(di),known(si)) else {
        return Ok(empty(NonRationalKnownMutual,missing));
    };

    // Order = third-open, driven, sensed. Invert the actual three-port
    // matrix, not either loaded two-port on its own. Y=adj(Z)/det(Z).
    let aacc=a.mul(&c).sub(&e.mul(&e));
    let aabb=a.mul(&b).sub(&d.mul(&d));
    let ab=e.mul(&t).sub(&c.mul(&d));
    let ac=d.mul(&t).sub(&b.mul(&e));
    let bc=d.mul(&e).sub(&a.mul(&t));
    let det=a.mul(&bbcc).add(&d.mul(&ab)).add(&e.mul(&ac));
    if aabb<=z || aacc<=z || det<=z {return Ok(empty(NotPositiveDefinite,missing));}
    let ga=bbcc.add(&ab).add(&ac);
    let gb=ab.add(&aacc).add(&bc);
    let gc=ac.add(&bc).add(&aabb);
    if ab>z || ac>z || bc>z || ga<z || gb<z || gc<z {
        return Ok(empty(NonPassiveAdmittance,missing));
    }
    let q=k.rational(q);
    let load=if q==z {None} else {Some(t.sub(&q).div(&c.mul(&q)).bracket())};
    let all=ga.add(&gb).add(&gc).div(&det);
    let pair=b.add(&c).sub(&t).sub(&t).div(&bbcc);
    Ok(LoadedIdleForecast {status:Projected,missing_pair:missing,mutual_ohm:Some(t.bracket()),
        sense_load_s:load, missing_pair_s:Some(pair.bracket()),triple_s:Some(all.bracket()),
        exact_triple:Some(all)})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ibread(vb:f64,vc:f64,ib:f64)->LoadedIdleRead {
        LoadedIdleRead {drive:1,sense:2,drive_v:vb,sense_v:vc,drive_a:ib,other_port_open:true}
    }
    fn twins(read:LoadedIdleRead)->LoadedIdleForecast {
        forecast_loaded_idle([85.;3],[Some(136.),Some(136.),None],read).unwrap()
    }
    fn directed(x:i64,y:i64)->Option<Bracket> {
        Some(Rat::from_i64(x).div(&Rat::from_i64(y)).bracket())
    }

    #[test]
    fn same_idle_ratio_separates_two_finite_passive_loads_only_with_driven_voltage() {
        for polarity in [1.,-1.] {
            for (vb,mut_den,g,bc,abc) in [(511./512.,1360,85,160,187),(121./128.,340,595,136,170)] {
                let f=twins(ibread(polarity*vb,polarity/32.,polarity*85.));
                assert_eq!(f.status,LoadedIdleStatus::Projected);
                assert_eq!(f.missing_pair,2);
                assert_eq!(f.mutual_ohm,directed(1,mut_den));
                assert_eq!(f.sense_load_s,directed(g,1));
                assert_eq!(f.missing_pair_s,directed(bc,1));
                assert_eq!(f.triple_s,directed(abc,1));
                assert_eq!(f.accepts_held_band([abc as f64;2]).unwrap(),Some(true));
            }
        }
    }

    #[test]
    fn finite_zero_coupling_does_not_identify_load_and_clamp_is_not_finite() {
        use LoadedIdleStatus::*;
        let a=forecast_loaded_idle([1.;3],[Some(2.),Some(2.),None],ibread(1.,0.,1.)).unwrap();
        assert_eq!(a.status,Projected);
        assert_eq!(a.mutual_ohm,directed(0,1));
        assert_eq!(a.sense_load_s,None); // potentially large nonzero load, not measured zero
        assert_eq!(a.triple_s,directed(3,1));
        let b=twins(ibread(1.,1./4.,85.));
        assert_eq!(b.status,Projected);
        assert_eq!(b.sense_load_s,directed(0,1));
        for r in [ibread(3./4.,0.,85.),ibread(1.01,0.2,85.),ibread(1.,-0.1,85.),
                  ibread(0.,0.,85.),ibread(-1.,0.,85.),ibread(0.2,0.3,85.)] {
            let bad=twins(r);
            assert_eq!(bad.status,IncompatibleLoadedRead);
            assert!(bad.mutual_ohm.is_none() && bad.accepts_held_band([1.,2.]).unwrap().is_none());
        }
    }

    #[test]
    fn a_potential_extra_return_has_the_same_two_observed_numbers() {
        // Normalize impedances by their common 1/85 factor. H and L share
        // z_AA=z_BB=z_CC=1 and z_AB=z_AC=1/4, I_B=1. H has Z_BC=1/4,
        // A open, finite shunt C. L has Z_BC=1/8, leaks to return at both
        // A and C. Both are passive. Treating L's A as open is unverifiable
        // from V_B,V_C alone and yields H's prediction, not L's actual ABC.
        let n=|a:i64,b:i64|Rat::from_i64(a).div(&Rat::from_i64(b));
        let (d,b,c)=(n(1,4),n(1,1),n(1,1));
        for (t,ia,ic,va,ra,rc) in [
            (n(1,4),n(0,1),n(-7,32),n(25,128),None,n(1,7)),
            (n(1,8),n(-11,56),n(-5,112),n(19,448),Some(n(19,88)),n(7,10)),
        ] {
            let vb=d.mul(&ia).add(&b).add(&t.mul(&ic));
            let vc=d.mul(&ia).add(&t).add(&c.mul(&ic));
            assert_eq!(vb,n(121,128));
            assert_eq!(vc,n(1,32));
            assert_eq!(d.add(&ia).add(&d.mul(&ic)),va);
            assert_eq!(vc.add(&rc.mul(&ic)),n(0,1));
            if let Some(r)=ra {assert_eq!(va.add(&r.mul(&ia)),n(0,1));}
        }
        let r=ibread(121./128.,1./32.,85.);
        assert_eq!(twins(r).triple_s,directed(170,1));
        let hold=twins(LoadedIdleRead {other_port_open:false,..r});
        assert_eq!(hold.status,LoadedIdleStatus::UnqualifiedOtherPort);
        assert_eq!(hold.triple_s,None);
    }

    #[test]
    fn globally_impossible_and_arithmetic_hold_are_distinct() {
        use LoadedIdleStatus::*;
        // Passes every local bound yet violates inverse-admittance sign.
        assert_eq!(twins(ibread(1.,1./32.,85.)).status,NonPassiveAdmittance);
        // t=b=c makes the open B,C principal block singular.
        assert_eq!(twins(ibread(1.,1.,85.)).status,NotPositiveDefinite);
        let r=ibread(1.,0.25,1.);
        let old=forecast_loaded_idle([1.,1.,2.],[Some(1.75),Some(2.5),None],r).unwrap();
        assert_eq!(old.status,NonRationalKnownMutual);
        let bad=forecast_loaded_idle([1.,1.,2.],[Some(1.),Some(2.5),None],r).unwrap();
        assert_eq!(bad.status,NotPositiveDefinite);
        let bad=forecast_loaded_idle([1.,1.,2.],[Some(2.25),Some(2.5),None],r).unwrap();
        assert_eq!(bad.status,IncompatiblePair);
    }

    #[test]
    fn irrational_loaded_root_projects_exactly_and_cannot_equal_its_neighbor_prints() {
        // Z_BC=(1+sqrt(17))/(16*5); ABC=5*(1+18/(15+sqrt(17))).
        let f=forecast_loaded_idle([5.;3],[Some(8.),Some(8.),None],
            ibread(15./16.,1./8.,5.)).unwrap();
        assert_eq!(f.status,LoadedIdleStatus::Projected);
        let k=QuadField::new(Rat::from_i64(17)).unwrap();
        let n=|x|k.rational(Rat::from_i64(x));
        let expected=n(5).mul(&n(1).add(&n(18).div(&n(15).add(&k.sqrt()))));
        assert_eq!(f.triple_s,Some(expected.bracket()));
        assert_eq!(f.mutual_ohm,Some(n(1).add(&k.sqrt()).div(&n(80)).bracket()));
        let [lo,hi]=f.triple_s.unwrap().map(Option::unwrap);
        assert_eq!(hi.to_bits(),lo.to_bits()+1);
        assert_eq!(f.accepts_held_band([lo,lo]).unwrap(),Some(false));
        assert_eq!(f.accepts_held_band([hi,hi]).unwrap(),Some(false));
        assert_eq!(f.accepts_held_band([lo,hi]).unwrap(),Some(true));
        for bad in [[0.,2.],[3.,2.],[1.,f64::INFINITY]] {
            assert!(f.accepts_held_band(bad).is_err());
        }
    }

    #[test]
    fn reject_wrong_coordinates_and_nonfinite_before_doing_algebra() {
        let q=|p,r|forecast_loaded_idle([85.;3],p,r);
        let ok=ibread(1.,0.,85.);
        let pairs=[Some(136.),Some(136.),None];
        for r in [
            LoadedIdleRead{drive:usize::MAX,..ok},LoadedIdleRead{sense:1,..ok},
            LoadedIdleRead{drive:0,..ok},LoadedIdleRead{drive_a:-0.,..ok},
            LoadedIdleRead{sense_v:f64::NAN,..ok},LoadedIdleRead{drive_v:f64::INFINITY,..ok}
        ] {assert!(q(pairs,r).is_err());}
        for p in [[None,None,None],[Some(136.),Some(136.),Some(136.)],[Some(-1.),Some(136.),None]] {
            assert!(q(p,ok).is_err());
        }
    }

    // Independent grounded integer graph: forward Y=ground+L(edges).
    // Compute calibration from its open responses, then solve the *loaded*
    // circuit directly by adding the sensor shunt to its nodal diagonal.
    // No reconstructed mutual, held conductance or unknown load goes into
    // calibration. Integer scales preserve the exact binary64 API.
    fn gcd(mut a:i64,mut b:i64)->i64{while b!=0{let c=a%b;a=b;b=c;}a}
    fn lcm(a:i64,b:i64)->i64{a/gcd(a,b)*b}
    fn reduced(n:i64,d:i64)->(i64,i64){let g=gcd(n,d);(n/g,d/g)}
    fn adj(y:[[i64;3];3])->([[i64;3];3],i64) {
        let mut o=[[0i64;3];3];
        for i in 0..3 {for j in 0..3 {
            let (m,n)=((j+1)%3,(j+2)%3);
            let (p,q)=((i+1)%3,(i+2)%3);
            o[i][j]=y[m][p]*y[n][q]-y[m][q]*y[n][p];
        }}
        let det=(0..3).map(|k|y[0][k]*o[k][0]).sum();
        (o,det)
    }

    #[test]
    fn direct_loaded_kcl_forward_replay_includes_zero_mutual_and_zero_shunts() {
        let mut n=0;
        let mut zero_transfer=0;
        let mut exact_load=0;
        for seed in 0..48 {
            let g=[1+seed%3, (seed/3)%3, 1+(seed/9)%3];
            let edges=[(seed/2)%4, (seed/5)%4, (seed/7)%3];
            let mut y=[[0i64;3];3];
            for j in 0..3{y[j][j]=g[j];}
            for (&(i,j),w) in PAIRS.iter().zip(edges) {
                y[i][i]+=w;y[j][j]+=w;y[i][j]-=w;y[j][i]-=w;
            }
            let (a,d)=adj(y);
            if d<=0{continue;}
            let solo=std::array::from_fn::<_,3,_>(|i|reduced(d,a[i][i]));
            let pair=PAIRS.map(|(i,j)|{
                let k=3-i-j;
                reduced((g[i]+g[j])*y[k][k]+g[k]*(-y[k][i]-y[k][j]),y[k][k])
            });
            let scale=solo.iter().chain(&pair).fold(1,|k,x|lcm(k,x.1));
            let sc=|p:(i64,i64)| p.0*(scale/p.1);
            let s=solo.map(|x|sc(x) as f64);
            let pp=pair.map(sc);
            for drive in 0..3 {for sense in 0..3 {
                if drive==sense {continue;}
                let m=slot(drive,sense);
                let pairs=std::array::from_fn(|k| if k==m{None}else{Some(pp[k] as f64)});
                for l in [0,1,5] {
                    let mut yl=y;yl[sense][sense]+=l;
                    let (loaded,det)=adj(yl);
                    let read=LoadedIdleRead{drive,sense,drive_v:loaded[drive][drive] as f64,
                        sense_v:loaded[sense][drive] as f64,drive_a:(scale*det) as f64,
                        other_port_open:true};
                    let f=forecast_loaded_idle(s,pairs,read).unwrap();
                    assert_eq!(f.status,LoadedIdleStatus::Projected);
                    assert_eq!(f.mutual_ohm,directed(a[sense][drive],d*scale));
                    assert_eq!(f.missing_pair_s,directed(pp[m],1));
                    assert_eq!(f.triple_s,directed(scale*g.iter().sum::<i64>(),1));
                    if a[sense][drive]==0 {
                        zero_transfer+=1;assert_eq!(f.sense_load_s,None);
                    } else {
                        exact_load+=1;assert_eq!(f.sense_load_s,directed(scale*l,1));
                    }
                    n+=1;
                }
            }}
        }
        assert!(n>=720 && zero_transfer>0 && exact_load>0);
    }
}
