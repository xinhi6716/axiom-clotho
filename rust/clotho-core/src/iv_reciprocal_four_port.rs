//! A sharp all-on forecast for a four-port, locally linear, reciprocal
//! grounded network from four singleton and five tied-pair measurements.
//! The unselected terminals are open (zero current); all measurements refer
//! to the same state, bias and common reference. Four terminals are not
//! four independent fabricated samples; this does not identify internal wiring.
//!
//! A positive definite impedance Z is effective-passive exactly when its
//! inverse has nonpositive off-diagonals and nonnegative row sums: the
//! negatives of the former realize the mutual edges, the latter the ground
//! shunts. With one missing mutual, a Schur complement on the two fully
//! specified terminals reduces *all* of those constraints to affine or
//! concave quadratic inequalities in one scalar. Checking every triple
//! separately is not sufficient. No grid, tolerance, or held label is used.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater, Less};

const PAIRS: [(usize, usize); 6] = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)];

pub type FourPortSupport = crate::iv_reciprocal_five_port::FivePortSupport;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FourPortStatus {
    Projected,
    IncompatiblePair,
    /// Physical local conditions passed but not all five candidate mutuals are rational.
    NonRationalMutual,
    NotPositiveDefinite,
    NoPassiveCompletion,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FourPortForecast {
    pub status: FourPortStatus,
    /// AB, AC, AD, BC, BD, CD in that order. The missing mutual is Z_ij, not 1/G_ij.
    pub missing_pair: usize,
    pub mutual_ohm: Option<FourPortSupport>,
    pub all_on_s: Option<FourPortSupport>,
    exact_all_on: Option<Interval>,
}

impl FourPortForecast {
    /// Overlap with the exact support, not the region between rounded machine
    /// displays. None means there is no projected model for this packet.
    pub fn accepts_held_band(&self, held_s: [f64;2]) -> Result<Option<bool>,String> {
        let [lo,hi] = held_s;
        if !lo.is_finite() || !hi.is_finite() || lo<=0. || lo>hi {
            return Err("held all-on band must be positive, finite and ordered".into());
        }
        Ok(self.exact_all_on.as_ref().map(|s| {
            let lo=s.lo.rational_like(Rat::from_f64(lo));
            let hi=s.hi.rational_like(Rat::from_f64(hi));
            (s.lo<hi || s.lo==hi && s.lc) && (s.hi>lo || s.hi==lo && s.hc)
        }))
    }
}

fn zero() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn minus(v:&Rat) -> Rat { zero().sub(v) }
fn twice(v:&Rat) -> Rat { v.add(v) }
fn sq(v:&Rat) -> Rat { v.mul(v) }
fn dot(x:&[Rat;2],y:&[Rat;2]) -> Rat { x[0].mul(&y[0]).add(&x[1].mul(&y[1])) }

#[derive(Clone, Debug, PartialEq)]
struct Interval { lo:Quad,hi:Quad,lc:bool,hc:bool }
impl Interval {
    fn set_lower(&mut self, x:Quad, closed:bool) {
        match x.cmp(&self.lo) {
            Greater => {self.lo=x;self.lc=closed;}, Equal => self.lc &= closed, Less => (),
        }
    }
    fn set_upper(&mut self, x:Quad, closed:bool) {
        match x.cmp(&self.hi) {
            Less => {self.hi=x;self.hc=closed;}, Equal => self.hc &= closed, Greater => (),
        }
    }
    fn valid(&self) -> bool { self.lo<self.hi || self.lo==self.hi && self.lc && self.hc }
    fn view(&self) -> FourPortSupport {
        FourPortSupport {lower:self.lo.bracket(),upper:self.hi.bracket(),
            lower_attained:self.lc,upper_attained:self.hc}
    }
    /// Intersect -h*w² + m*w + k >= 0 (or > 0 for positive definiteness).
    /// For this Schur form h >= 0. Zero leading and linear terms are legal.
    fn clip(&mut self, h:&Rat, m:&Rat, k:&Rat, strict:bool) -> bool {
        let closed=!strict;
        if h.sign()==Equal {
            if m.sign()==Equal { return self.valid() && (k.sign()==Greater || closed && k.sign()==Equal); }
            let root=self.lo.rational_like(minus(k).div(m));
            if m.sign()==Greater { self.set_lower(root,closed); } else { self.set_upper(root,closed); }
        } else {
            debug_assert_eq!(h.sign(),Greater);
            let center=m.div(&twice(h));
            let rad=sq(&center).add(&k.div(h));
            if rad.sign()==Less || strict && rad.sign()==Equal {return false;}
            let field=QuadField::new(rad).expect("nonnegative completed-square radicand");
            self.set_lower(field.element(center.clone(),Rat::from_i64(-1)),closed);
            self.set_upper(field.element(center,one()),closed);
        }
        self.valid()
    }
}

/// Three Schur factors suffice for the all-on residual:
/// G = sum(K) + (n0 - 2*p*q*w)/(d0 - w²).
fn target(w:&Quad,sum_k:&Rat,n0:&Rat,pq:&Rat,d0:&Rat) -> Result<Quad,String> {
    let lift=|v:&Rat| w.rational_like(v.clone());
    let d=lift(d0).sub(&w.mul(w));
    let n=lift(n0).sub(&w.mul(&lift(&twice(pq))));
    let z=lift(&zero());
    let residual=if d!=z {
        n.div(&d)
    } else {
        // Every feasible ground current h_i=(Y*1)_i is nonnegative.
        // Z*h=1 and Z>=0 give h_i<=1/Z_ii, so G stays finite at a
        // singular endpoint. Its simple zero cancels; use the one-sided limit.
        if n!=z || *w==z {return Err("inconsistent four-port singular limit".into());}
        lift(pq).div(w)
    };
    Ok(lift(sum_k).add(&residual))
}

/// Exactly one pair among AB, AC, AD, BC, BD, CD must be absent. All other
/// input points are positive finite conductances in siemens, taken as exact
/// binary64 values. A nonsquare known mutual is an arithmetic abstention.
pub fn forecast_reciprocal_four_port(
    singles_s:[f64;4], pairs_s:[Option<f64>;6],
) -> Result<FourPortForecast,String> {
    if pairs_s.iter().filter(|x|x.is_none()).count()!=1
        || singles_s.iter().chain(pairs_s.iter().flatten()).any(|x|!x.is_finite() || *x<=0.) {
        return Err("four-port forecast needs four positive singles and five positive named pairs".into());
    }
    use FourPortStatus::*;
    let missing=pairs_s.iter().position(Option::is_none).expect("exactly one missing");
    let empty=|status| FourPortForecast {status,missing_pair:missing,
        mutual_ohm:None,all_on_s:None,exact_all_on:None};
    let s=singles_s.map(Rat::from_f64);
    let p=pairs_s.map(|x|x.map(Rat::from_f64));
    for (g,(i,j)) in p.iter().zip(PAIRS) {
        if g.as_ref().map_or(false,|v| v<&s[i] || v<&s[j] || v>&s[i].add(&s[j])) {
            return Ok(empty(IncompatiblePair));
        }
    }
    if p.iter().zip(PAIRS).any(|(g,(i,j))| g.as_ref()==Some(&s[i]) && s[i]==s[j]) {
        return Ok(empty(NotPositiveDefinite));
    }
    let z0=zero();
    let unit=one();
    let mut z:[[Rat;4];4]=std::array::from_fn(|_|std::array::from_fn(|_|zero()));
    for i in 0..4 {z[i][i]=unit.div(&s[i]);}
    for (g,(i,j)) in p.iter().zip(PAIRS) {
        if let Some(g)=g {
            let r=unit.div(g);
            let rad=z[i][i].sub(&r).mul(&z[j][j].sub(&r));
            let Some(root)=rad.sqrt_exact() else {return Ok(empty(NonRationalMutual));};
            z[i][j]=r.sub(&root);
            z[j][i]=z[i][j].clone();
        }
    }
    let (b,c)=PAIRS[missing];
    let mut known=(0..4).filter(|&i|i!=b && i!=c);
    let (i,j)=(known.next().expect("two known ports"),known.next().expect("two known ports"));
    // K is the inverse of A=Z on the two fully specified ports.
    let det_a=z[i][i].mul(&z[j][j]).sub(&sq(&z[i][j]));
    if det_a<=z0 {return Ok(empty(NotPositiveDefinite));}
    let k00=z[j][j].div(&det_a);
    let k11=z[i][i].div(&det_a);
    let edge=z[i][j].div(&det_a); // -K_01
    let k=[k00.sub(&edge),k11.sub(&edge)]; // K*1
    let u=[z[i][b].clone(),z[j][b].clone()];
    let v=[z[i][c].clone(),z[j][c].clone()];
    let apply_k=|u:&[Rat;2]| [k00.mul(&u[0]).sub(&edge.mul(&u[1])),
                               k11.mul(&u[1]).sub(&edge.mul(&u[0]))];
    let x=apply_k(&u);
    let y=apply_k(&v);
    let bp=z[b][b].sub(&dot(&u,&x));
    let cp=z[c][c].sub(&dot(&v,&y));
    if bp<=z0 || cp<=z0 {return Ok(empty(NotPositiveDefinite));}
    let nu=dot(&u,&y);
    let p=unit.sub(&x[0]).sub(&x[1]);
    let q=unit.sub(&y[0]).sub(&y[1]);
    // A principal open-port reduction of a passive network stays passive:
    // Kron reduction of its admittance preserves the edge/shunt signs.
    // On A, A+B and A+C the listed signs are therefore necessary.
    if edge<z0 || k.iter().chain(&x).chain(&y).chain([&p,&q]).any(|a|a<&z0) {
        return Ok(empty(NoPassiveCompletion));
    }
    let field=QuadField::new(z0.clone())?;
    // w=t-u^T K v must be nonnegative from the BC admittance edge;
    // 0<=t<=min(Zbb,Zcc) follows from the passive maximum principle.
    let mut w=Interval{
        lo:field.rational(z0.clone().max(minus(&nu))),
        hi:field.rational(z[b][b].clone().min(z[c][c].clone()).sub(&nu)),
        lc:true,hc:true,
    };
    let d0=bp.mul(&cp);
    let hb=p.mul(&cp);
    let hc=q.mul(&bp);
    // D=d0-w²>0; H_B=p*c'-q*w, H_C=q*b'-p*w are the residual
    // B and C ground shunts multiplied by D.
    if !w.clip(&unit,&z0,&d0,true)
       || !w.clip(&z0,&minus(&q),&hb,false) || !w.clip(&z0,&minus(&p),&hc,false) {
        return Ok(empty(NoPassiveCompletion));
    }
    for r in 0..2 {
        let ground0=k[r].mul(&d0).sub(&x[r].mul(&hb)).sub(&y[r].mul(&hc));
        let ground1=x[r].mul(&q).add(&y[r].mul(&p));
        if !w.clip(&z0,&minus(&y[r]),&x[r].mul(&cp),false)
            || !w.clip(&z0,&minus(&x[r]),&y[r].mul(&bp),false)
            || !w.clip(&k[r],&ground1,&ground0,false) {
            return Ok(empty(NoPassiveCompletion));
        }
    }
    // Unlike a three-port, the surviving A block has an INTERNAL edge.
    // It can exclude every completion even when all four triples are compatible.
    let edge0=edge.mul(&d0).sub(&cp.mul(&x[0]).mul(&x[1])).sub(&bp.mul(&y[0]).mul(&y[1]));
    let edge1=x[0].mul(&y[1]).add(&y[0].mul(&x[1]));
    if !w.clip(&edge,&edge1,&edge0,false) {return Ok(empty(NoPassiveCompletion));}

    let sum_k=k[0].add(&k[1]);
    let n0=sq(&p).mul(&cp).add(&sq(&q).mul(&bp));
    let pq=p.mul(&q);
    // dG/dw=-2*(H_B/D)*(H_C/D)<=0. A nonconstant rational function
    // cannot be flat on just a subinterval; flat endpoints imply an attained point.
    let glo=target(&w.hi,&sum_k,&n0,&pq,&d0)?;
    let ghi=target(&w.lo,&sum_k,&n0,&pq,&d0)?;
    let flat=glo==ghi;
    let g=Interval{lo:glo,hi:ghi,lc:w.hc || flat,hc:w.lc || flat};
    let t=Interval{lo:w.lo.add(&field.rational(nu.clone())),hi:w.hi.add(&field.rational(nu)),lc:w.lc,hc:w.hc};
    Ok(FourPortForecast{status:Projected,missing_pair:missing,mutual_ohm:Some(t.view()),
        all_on_s:Some(g.view()),exact_all_on:Some(g)})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_reciprocal_three_port::{forecast_reciprocal_three_port,ReciprocalStatus};
    fn frac(n:i64,d:i64)->Rat {Rat::from_i64(n).div(&Rat::from_i64(d))}
    fn exact(v:f64)->[Option<f64>;2] {[Some(v);2]}
    fn slot(a:usize,b:usize)->usize {
        PAIRS.iter().position(|&(i,j)|(a,b)==(i,j) || (a,b)==(j,i)).unwrap()
    }

    #[test]
    fn nine_mask_twins_exact_open_limit_and_all_label_permutations() {
        // Two passive synthetic graphs realize 416/7 and 117/2 S for the
        // same nine reads; solve over ALL passive completions, not just those two.
        let pairs=[Some(48.),Some(48.),Some(52.),None,Some(52.),Some(52.)];
        for i in 0..4 {for j in 0..4 {for k in 0..4 {
            if i==j || i==k || j==k {continue;}
            let perm=[i,j,k,6-i-j-k];
            let raw=PAIRS.map(|(a,b)|pairs[slot(perm[a],perm[b])]);
            let out=forecast_reciprocal_four_port([39.;4],raw).unwrap();
            assert_eq!(out.status,FourPortStatus::Projected);
            assert_eq!(out.missing_pair,raw.iter().position(Option::is_none).unwrap());
            let z=out.mutual_ohm.as_ref().unwrap();
            assert_eq!((z.lower,z.upper,z.lower_attained,z.upper_attained),
                (frac(7,624).bracket(),frac(1,39).bracket(),true,false));
            let g=out.all_on_s.as_ref().unwrap();
            assert_eq!((g.lower,g.upper,g.lower_attained,g.upper_attained),
                (frac(169,3).bracket(),frac(182,3).bracket(),false,true));
            for x in [416./7.,117./2.,60.5] {
                assert_eq!(out.accepts_held_band([x;2]).unwrap(),Some(true));
            }
            for (v,ok) in [(g.lower[0],false),(g.lower[1],true),(g.upper[0],true),(g.upper[1],false)] {
                assert_eq!(out.accepts_held_band([v.unwrap();2]).unwrap(),Some(ok));
            }
        }}}
    }

    #[test]
    fn every_physical_triple_can_pass_while_no_global_completion_exists() {
        let full=[160.,136.,136.,136.,136.,160.];
        for h in 0..4 {
            let v:Vec<_>=(0..4).filter(|&i|i!=h).collect();
            let pair=[full[slot(v[0],v[1])],full[slot(v[0],v[2])],full[slot(v[1],v[2])]];
            let f=forecast_reciprocal_three_port([85.;3],pair).unwrap();
            assert_eq!(f.status,ReciprocalStatus::Projected);
            assert_eq!(f.triple_s,Some(exact(187.)));
        }
        // Strict SPD forces t<1 at the unscaled omitted AB port, but
        // nonpositive Y_CD requires t>=1. The last global edge matters.
        let mut p=full.map(Some);
        p[0]=None;
        let f=forecast_reciprocal_four_port([85.;4],p).unwrap();
        assert_eq!(f.status,FourPortStatus::NoPassiveCompletion);
        assert!(f.mutual_ohm.is_none() && f.all_on_s.is_none());
        assert_eq!(f.accepts_held_band([187.;2]).unwrap(),None);
    }

    #[test]
    fn identically_flat_response_is_attained_even_when_mutual_pole_is_open() {
        // B and C return through A, D is a separate parallel shunt.
        let f=forecast_reciprocal_four_port([1.,0.5,0.5,0.25],
            [Some(1.),Some(1.),Some(1.25),None,Some(0.75),Some(0.75)]).unwrap();
        let t=f.mutual_ohm.unwrap(); let g=f.all_on_s.unwrap();
        assert_eq!((t.lower,t.upper,t.lower_attained,t.upper_attained),(exact(1.),exact(2.),true,false));
        assert_eq!((g.lower,g.upper,g.lower_attained,g.upper_attained),(exact(1.25),exact(1.25),true,true));
    }

    #[test]
    fn irrational_four_port_extreme_scores_against_exact_not_displayed_endpoint() {
        // Isolated 16 S port D adds exactly 16 S: the other ports realize
        // a closed zero-ground boundary at w corresponding to 1-sqrt(1/2).
        let f=forecast_reciprocal_four_port([110.,330.,165.,16.],
            [Some(360.),Some(176.),Some(126.),None,Some(346.),Some(181.)]).unwrap();
        assert_eq!(f.status,FourPortStatus::Projected);
        let g=f.all_on_s.as_ref().unwrap();
        let field=QuadField::new(frac(1,2)).unwrap();
        let val=field.element(frac(6,1),frac(16,1)).div(&field.element(frac(1,1),frac(18,1)))
            .mul(&field.rational(frac(330,1))).add(&field.rational(frac(16,1)));
        assert_eq!((g.lower,g.upper,g.lower_attained,g.upper_attained),
            (frac(2664,7).bracket(),val.bracket(),true,true));
        let [a,b]=g.upper.map(Option::unwrap);
        assert!(a<b);
        assert_eq!(f.accepts_held_band([a;2]).unwrap(),Some(true));
        assert_eq!(f.accepts_held_band([b;2]).unwrap(),Some(false));
    }

    #[test]
    fn malformed_cardinality_local_conflicts_and_arithmetic_abstention_do_not_project() {
        for pairs in [[None;6],[Some(2.);6]] {
            assert!(forecast_reciprocal_four_port([1.;4],pairs).is_err());
        }
        let mut p=[Some(2.),Some(2.5),Some(2.),None,Some(2.),Some(3.)];
        assert_eq!(forecast_reciprocal_four_port([1.,1.,2.,1.],p).unwrap().status,
            FourPortStatus::NonRationalMutual);
        p[0]=Some(1.);
        assert_eq!(forecast_reciprocal_four_port([1.,1.,2.,1.],p).unwrap().status,
            FourPortStatus::NotPositiveDefinite);
        p[0]=Some(2.5);
        assert_eq!(forecast_reciprocal_four_port([1.,1.,2.,1.],p).unwrap().status,
            FourPortStatus::IncompatiblePair);
        p[0]=Some(f64::INFINITY);
        assert!(forecast_reciprocal_four_port([1.,1.,2.,1.],p).is_err());
    }

    #[test]
    fn finite_input_extremes_do_not_become_finite_replacements_for_overflow() {
        let tiny=f64::from_bits(1);
        for s in [tiny,f64::MAX/2.] {
            let mut p=[Some(2.*s);6]; p[2]=None;
            let f=forecast_reciprocal_four_port([s;4],p).unwrap();
            let span=f.all_on_s.as_ref().unwrap();
            assert!(!span.lower_attained && span.upper_attained);
            if s==tiny {
                assert_eq!((span.lower,span.upper),(exact(3.*s),exact(4.*s)));
                assert_eq!(f.accepts_held_band([3.*s;2]).unwrap(),Some(false));
            } else {
                assert_eq!((span.lower,span.upper),([Some(f64::MAX),None],[Some(f64::MAX),None]));
                assert_eq!(f.accepts_held_band([f64::MAX;2]).unwrap(),Some(false));
            }
            for b in [[0.,1.],[2.,1.],[1.,f64::INFINITY],[f64::NAN,2.]] {
                assert!(f.accepts_held_band(b).is_err());
            }
        }
    }

    // Independent integer forward oracle. Identify the equipotential drives as
    // one node instead of reconstructing the impedance. Schur-eliminating idle
    // nodes gives G(mask)=det(merged Y)/det(Y_idle). All inputs and held values
    // are scaled together to exact binary64 integers; no rounding of readings.
    fn det(m:&[Vec<i128>])->i128 {
        if m.is_empty() {return 1;}
        if m.len()==1 {return m[0][0];}
        (0..m.len()).map(|j|{
            let minor:Vec<_>=m[1..].iter().map(|row|row.iter().enumerate()
                .filter_map(|(k,&val)|(k!=j).then_some(val)).collect()).collect();
            (if j%2==0 {1} else {-1})*m[0][j]*det(&minor)
        }).sum()
    }
    fn gcd(mut a:i128,mut b:i128)->i128 {
        while b!=0 {(a,b)=(b,a%b);} a.abs()
    }
    fn driven(y:&[[i128;4];4],mask:usize)->(i128,i128) {
        let mut groups=vec![(0..4).filter(|i|mask & (1<<i)!=0).collect::<Vec<_>>()];
        groups.extend((0..4).filter(|i|mask & (1<<i)==0).map(|i| vec![i]));
        let merged:Vec<Vec<_>>=groups.iter().map(|a|groups.iter().map(|b|
            a.iter().map(|&i|b.iter().map(|&j|y[i][j]).sum::<i128>()).sum::<i128>()
        ).collect()).collect();
        let idle:Vec<_>=merged[1..].iter().map(|r|r[1..].to_vec()).collect();
        let a=det(&merged); let b=det(&idle); let g=gcd(a,b);
        (a/g,b/g)
    }
    #[test]
    fn held_all_on_and_transfer_on_independent_generated_grounded_maps() {
        let mut rng=0xe42d_b1af_23d5_u64;
        let mut pick=||{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;(rng%3) as i128};
        let mut count=0;
        for _ in 0..1024 {
            let mut y=[[0;4];4];
            let grounds:[i128;4]=std::array::from_fn(|i|{let g=pick();y[i][i]=g;g});
            for (i,j) in PAIRS {
                let e=pick();y[i][i]+=e;y[j][j]+=e;y[i][j]-=e;y[j][i]-=e;
            }
            let main:Vec<_>=y.iter().map(|r|r.to_vec()).collect();
            let d=det(&main);
            if d==0 {continue;}
            let singles:[_;4]=std::array::from_fn(|i|driven(&y,1<<i));
            let pairs=PAIRS.map(|(i,j)|driven(&y,(1<<i)|(1<<j)));
            let scale=singles.iter().chain(&pairs).fold(1,|l,&(_,r)|l/gcd(l,r)*r);
            if scale>100_000_000_000 {continue;}
            let exact_int=|(a,b):(i128,i128)|{let v=a*(scale/b);assert!(v<(1i128<<53));v as f64};
            let s=singles.map(exact_int);
            let observed=pairs.map(exact_int);
            let g=(scale*grounds.iter().sum::<i128>()) as f64;
            for (m,(i,j)) in PAIRS.iter().copied().enumerate() {
                let mut p=observed.map(Some);p[m]=None;
                let f=forecast_reciprocal_four_port(s,p).unwrap();
                assert_eq!(f.status,FourPortStatus::Projected);
                assert_eq!(f.accepts_held_band([g;2]).unwrap(),Some(true));
                let cof:Vec<_>=main.iter().enumerate().filter(|(k,_)|*k!=j).map(|(_,r)|
                    r.iter().enumerate().filter_map(|(k,&v)|(k!=i).then_some(v)).collect()).collect();
                let signed=if (i+j)%2==0 {det(&cof)} else {-det(&cof)};
                let actual=frac(signed as i64,(d*scale) as i64);
                let t=f.mutual_ohm.unwrap();
                if let Some(lo)=t.lower[0] {assert!(actual>=Rat::from_f64(lo));}
                if let Some(hi)=t.upper[1] {assert!(actual<=Rat::from_f64(hi));}
            }
            count+=1;
            if count==64 {break;}
        }
        assert_eq!(count,64);
    }
}
