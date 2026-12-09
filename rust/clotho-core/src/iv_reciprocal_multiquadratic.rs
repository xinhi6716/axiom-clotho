//! A three-port predictor for six exact single/pair open-mask conductances.
//! At one unchanged, reciprocal, grounded, locally linear operating condition,
//! three measured pairs give up to three *different* real square roots.
//! This module handles all of them without assuming a common quadratic field.
//! The held all-on response is not supplied to the inverse.
//!
//! With Z the open-circuit impedance, the physical lower root for pair ij is
//! w - sqrt((Zii-w)(Zjj-w)), where w is the reciprocal pair conductance.
//! Demand SPD Z, nonpositive offdiagonals of Y=Z^-1, and nonnegative row
//! sums of Y. These conditions admit the finite effective graph with branch
//! edges -Yij and shunts (Y1)i; they do not identify any interior wiring.
//! The reported bracket is binary64 rounding of one exact point, not noise
//! tolerance, measurement uncertainty, or a statistical prediction interval.
use crate::iv_forest_quadratic::QuadField;
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{self, Equal, Greater, Less};

const PAIRS: [(usize,usize);3] = [(0,1),(0,2),(1,2)];
type Directed = [Option<f64>;2];
fn zero() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn square(a: &Rat) -> Rat { a.mul(a) }

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum MultiquadraticStatus {
    Projected,
    IncompatiblePair,
    NotPositiveDefinite,
    NonPassiveAdmittance,
}

#[derive(Clone,Debug,PartialEq)]
pub struct MultiquadraticForecast {
    pub status: MultiquadraticStatus,
    /// Number of independent positive nonsquare classes; degree = 2^rank.
    /// None means local conductance bounds failed before a field was formed.
    pub square_class_rank: Option<usize>,
    pub triple_s: Option<Directed>,
    /// Pair-local candidate mutuals in AB, AC, BC order, even on global failure.
    pub mutual_ohm: [Option<Directed>;3],
    pub effective_tree_compatible: Option<bool>,
    pub mutual_minimum_repeated: Option<bool>,
    exact: Option<Ratio>,
}

impl MultiquadraticForecast {
    /// True only if the unique frozen point is in this positive closed band.
    /// Adjacent displayed floats around a nonrepresentable point both miss it.
    pub fn accepts_held_band(&self, held_s: [f64;2]) -> Result<Option<bool>,String> {
        let [a,b] = held_s;
        if !(a.is_finite() && b.is_finite() && a > 0.0 && a <= b) {
            return Err("held conductance band must be finite, positive and ordered".into());
        }
        Ok(self.exact.as_ref().map(|q|
            q.compare(&Rat::from_f64(a)) != Less && q.compare(&Rat::from_f64(b)) != Greater
        ))
    }
}

// Mask m denotes the positive square root of product[m].  XOR combines
// unmatched factors; their intersection yields a rational factor. The
// chosen generators are independent modulo rational squares, hence these
// monomials form a basis (including when an input radicand is a product of
// previously seen classes). Size is bounded by 8 even in the worst case.
#[derive(Clone,Debug,PartialEq)]
struct Field {
    product: Vec<Rat>,
    root_bounds: Vec<(Rat,Rat)>,
}
#[derive(Clone,Debug,PartialEq)]
struct Elem(Vec<Rat>);

impl Elem {
    fn add(&self, r: &Self) -> Self {
        Self(self.0.iter().zip(&r.0).map(|(a,b)|a.add(b)).collect())
    }
    fn sub(&self, r: &Self) -> Self {
        Self(self.0.iter().zip(&r.0).map(|(a,b)|a.sub(b)).collect())
    }
    fn scale(&self, q: &Rat) -> Self {
        Self(self.0.iter().map(|a| a.mul(q)).collect())
    }
}

// For nonsquare d>0, factor d=s²u with 1<=u<4. Exact powers of 2 prevent
// huge or tiny binary64 inputs from making the auxiliary approximate bounds
// overflow. No rounded root participates in determining a square class.
fn normalize_square_class(d: &Rat) -> (Rat,Rat) {
    let mut u=d.clone();
    let mut s=one();
    let step=Rat::from_f64(2.0f64.powi(450));
    let wide=square(&step);
    let tiny=one().div(&wide);
    while u >= wide { u=u.div(&wide); s=s.mul(&step); }
    while u < tiny { u=u.mul(&wide); s=s.div(&step); }
    let lower=u.bracket()[0].expect("reduced radicand in normal binary64 range");
    let exp=((lower.to_bits()>>52) as i32)-1023;
    let pow=Rat::from_f64(2.0f64.powi(exp.div_euclid(2)));
    (u.div(&square(&pow)), s.mul(&pow))
}

impl Field {
    /// Returns the field and the nonnegative square-root embedding of each
    /// observed radicand (mask, rational coefficient). No integer factoring.
    fn with_roots(ds: &[Rat;3]) -> Result<(Self,[(usize,Rat);3]),String> {
        let mut product=vec![one()];
        let mut repr=std::array::from_fn(|_|(0,zero()));
        for (j,d) in ds.iter().enumerate() {
            if d.sign()==Less { return Err("negative pair radicand".into()); }
            if let Some(v)=d.sqrt_exact() { repr[j]=(0,v); continue; }
            let (u,scale)=normalize_square_class(d);
            if let Some((mask,v))=product.iter().enumerate().find_map(|(m,p)|
                u.div(p).sqrt_exact().map(|q|(m,scale.mul(&q)))) {
                repr[j]=(mask,v);
            } else {
                let n=product.len();
                for m in 0..n { product.push(product[m].mul(&u)); }
                repr[j]=(n,scale);
            }
        }
        // Each auxiliary monomial lies in [1,8]. One exact Newton step from
        // a directed upper float gives a much tighter rational bracket. The
        // sign fallback below is algebraic even if this enclosure overlaps 0.
        let mut root_bounds=vec![(one(),one())];
        let two=Rat::from_i64(2);
        for p in product.iter().skip(1) {
            let upper=QuadField::new(p.clone())?.sqrt().bracket()[1]
                .expect("normalized auxiliary root has finite upper endpoint");
            let q=Rat::from_f64(upper);
            let hi=q.add(&p.div(&q)).div(&two);
            root_bounds.push((p.div(&hi),hi));
        }
        Ok((Self{product,root_bounds},repr))
    }

    fn constant(&self, a: Rat) -> Elem {
        let mut e=vec![zero();self.product.len()];
        e[0]=a;
        Elem(e)
    }
    fn root(&self, repr: &(usize,Rat)) -> Elem {
        let mut e=self.constant(zero());
        e.0[repr.0]=repr.1.clone();
        e
    }
    fn mul_coeffs(&self, a: &[Rat], b: &[Rat]) -> Vec<Rat> {
        debug_assert_eq!(a.len(),b.len());
        let mut out=vec![zero();a.len()];
        for (i,x) in a.iter().enumerate().filter(|(_,q)|q.sign()!=Equal) {
            for (j,y) in b.iter().enumerate().filter(|(_,q)|q.sign()!=Equal) {
                let v=x.mul(y);
                let term=if i&j==0 {v} else {v.mul(&self.product[i&j])};
                out[i^j]=out[i^j].add(&term);
            }
        }
        out
    }
    fn mul(&self, a:&Elem,b:&Elem)->Elem { Elem(self.mul_coeffs(&a.0,&b.0)) }
    fn enclose(&self, a:&[Rat])->(Rat,Rat) {
        let (mut lo,mut hi)=(a[0].clone(),a[0].clone());
        for (i,c) in a.iter().enumerate().skip(1) {
            let (l,h)=&self.root_bounds[i];
            match c.sign() {
                Greater=>{lo=lo.add(&c.mul(l));hi=hi.add(&c.mul(h));}
                Less=>{lo=lo.add(&c.mul(h));hi=hi.add(&c.mul(l));}
                Equal=>{},
            }
        }
        (lo,hi)
    }
    fn sign_coeffs(&self, a:&[Rat]) -> Ordering {
        let mut pos=false;
        let mut neg=false;
        for q in a {
            match q.sign(){Greater=>pos=true,Less=>neg=true,Equal=>{}}
        }
        if !neg {return if pos {Greater}else{Equal};}
        if !pos {return Less;}
        let (lo,hi)=self.enclose(a);
        if lo.sign()==Greater {return Greater;}
        if hi.sign()==Less {return Less;}
        // a=U+sqrt(d)V; compare signs before squaring. For opposite
        // signs the norm U²-dV² lies in the *lower* field. Strict descent
        // continues even when cancellation exhausts the auxiliary bounds.
        let half=a.len()/2;
        let (u,v)=a.split_at(half);
        let su=self.sign_coeffs(u);
        let sv=self.sign_coeffs(v);
        if sv==Equal {return su;}
        if su==Equal || su==sv {return sv;}
        let usq=self.mul_coeffs(u,u);
        let vsq=self.mul_coeffs(v,v);
        let norm:Vec<_>=usq.iter().zip(vsq).map(|(x,y)|x.sub(&y.mul(&self.product[half]))).collect();
        let cmp=self.sign_coeffs(&norm);
        if su==Greater {cmp} else {cmp.reverse()}
    }
    fn sign(&self,e:&Elem)->Ordering { self.sign_coeffs(&e.0) }
}

// det>0, so compare sum(adj(Z)) to x det(Z) without ever dividing in a
// general algebraic field. Frozen queries retain these exact polynomials.
#[derive(Clone,Debug,PartialEq)]
struct Ratio { field:Field,num:Elem,den:Elem }
impl Ratio {
    fn compare(&self,x:&Rat)->Ordering {
        self.field.sign(&self.num.sub(&self.den.scale(x)))
    }
    fn bracket(&self, s:&[Rat;3])->Directed {
        if self.field.product.len()==1 {
            return self.num.0[0].div(&self.den.0[0]).bracket();
        }
        // For a physical network the held value lies between the largest
        // singleton and their sum. For the upper bound, h=Y1>=0 and Z has
        // nonnegative entries, hence 1=(Zh)_i>=Zii h_i.
        // For the lower bound, tying extra ports to unit voltage can only
        // increase the minimum Dirichlet energy (or use Cauchy-Schwarz).
        let mut l=s.iter().max().expect("three singleton values").clone();
        let mut h=s[0].add(&s[1]).add(&s[2]);
        let (nl,nh)=self.field.enclose(&self.num.0);
        let (dl,dh)=self.field.enclose(&self.den.0);
        if dl.sign()==Greater {
            if nl.sign()==Greater { l=l.max(nl.div(&dh)); }
            h=h.min(nh.div(&dl));
        }
        let mut lo=l.bracket()[0].expect("nonnegative lower bracket").to_bits();
        let max=f64::MAX.to_bits();
        let mut hi=h.bracket()[1].map_or(max,f64::to_bits);
        let compare=|bits|self.compare(&Rat::from_f64(f64::from_bits(bits)));
        if compare(lo)==Equal {return [Some(f64::from_bits(lo));2];}
        if lo==max {return [Some(f64::MAX),None];}
        match compare(hi) {
            Equal=>return [Some(f64::from_bits(hi));2],
            Greater=>{debug_assert_eq!(hi,max);return [Some(f64::MAX),None];}
            Less=>{},
        }
        while hi-lo>1 {
            let mid=lo+(hi-lo)/2;
            match compare(mid) {
                Less=>hi=mid, Greater=>lo=mid, Equal=>return [Some(f64::from_bits(mid));2],
            }
        }
        [Some(f64::from_bits(lo)),Some(f64::from_bits(hi))]
    }
}

fn empty(status:MultiquadraticStatus,rank:Option<usize>,mutual_ohm:[Option<Directed>;3])->MultiquadraticForecast {
    MultiquadraticForecast{status,square_class_rank:rank,mutual_ohm,triple_s:None,
        effective_tree_compatible:None,mutual_minimum_repeated:None,exact:None}
}

/// Use point conductances [A,B,C] and [AB,AC,BC], in siemens, with idle
/// ports open in every mask. Assumes an unchanged state and sense face.
pub fn forecast_reciprocal_multiquadratic_three_port(
    singles_s:[f64;3],pairs_s:[f64;3],
)->Result<MultiquadraticForecast,String> {
    use MultiquadraticStatus::*;
    if singles_s.iter().chain(&pairs_s).any(|x|!x.is_finite() || *x<=0.0) {
        return Err("singleton and pair conductances must be finite and positive".into());
    }
    let s=singles_s.map(Rat::from_f64);
    let p=pairs_s.map(Rat::from_f64);
    if PAIRS.iter().enumerate().any(|(k,&(i,j))|
        p[k]<s[i] || p[k]<s[j] || p[k]>s[i].add(&s[j])) {
        return Ok(empty(IncompatiblePair,None,[None;3]));
    }
    let d=s.clone().map(|v|one().div(&v));
    let w=p.map(|v|one().div(&v));
    let rad=std::array::from_fn(|k|{
        let (i,j)=PAIRS[k]; d[i].sub(&w[k]).mul(&d[j].sub(&w[k]))
    });
    let (f,roots)=Field::with_roots(&rad)?;
    let rank=Some(f.product.len().trailing_zeros() as usize);
    let m:[Elem;3]=std::array::from_fn(|k| f.constant(w[k].clone()).sub(&f.root(&roots[k])));
    let mut bounds=[None;3];
    for k in 0..3 {
        bounds[k]=Some(QuadField::new(rad[k].clone())?.element(w[k].clone(),Rat::from_i64(-1)).bracket());
    }
    let [a,b,c]=d.map(|z|f.constant(z));
    let [x,y,z]=&m;
    // Exact 3x3 adjugate: the inverse sign tests need no division.
    let u=f.mul(&b,&c).sub(&f.mul(z,z));
    let v=f.mul(&a,&c).sub(&f.mul(y,y));
    let t=f.mul(&a,&b).sub(&f.mul(x,x));
    let h=f.mul(y,z).sub(&f.mul(&c,x));
    let j=f.mul(x,z).sub(&f.mul(&b,y));
    let k=f.mul(x,y).sub(&f.mul(&a,z));
    let det=f.mul(&a,&u).add(&f.mul(x,&h)).add(&f.mul(y,&j));
    if f.sign(&t)!=Greater || f.sign(&det)!=Greater {
        return Ok(empty(NotPositiveDefinite,rank,bounds));
    }
    let row=[u.add(&h).add(&j),v.add(&h).add(&k),t.add(&j).add(&k)];
    if [&h,&j,&k].iter().any(|v|f.sign(v)==Greater) || row.iter().any(|v|f.sign(v)==Less) {
        return Ok(empty(NonPassiveAdmittance,rank,bounds));
    }
    let cmp=|l:&Elem,r:&Elem|f.sign(&l.sub(r));
    let repeated= (x==y && cmp(x,z)!=Greater) || (x==z && cmp(x,y)!=Greater)
        || (y==z && cmp(y,x)!=Greater);
    let tree=repeated && cmp(&a,x)==Greater && cmp(&a,y)==Greater && cmp(&b,x)==Greater
        && cmp(&b,z)==Greater && cmp(&c,y)==Greater && cmp(&c,z)==Greater;
    let num=row[0].add(&row[1]).add(&row[2]);
    let g=Ratio{field:f,num,den:det};
    Ok(MultiquadraticForecast{status:Projected,square_class_rank:rank,mutual_ohm:bounds,
        triple_s:Some(g.bracket(&s)),effective_tree_compatible:Some(tree),
        mutual_minimum_repeated:Some(repeated),exact:Some(g)})
}

#[cfg(test)]
mod tests {
    use super::*;
    use MultiquadraticStatus::*;
    fn n(k:i64)->Rat { Rat::from_i64(k) }
    fn all(s:[f64;3],p:[f64;3])->MultiquadraticForecast {
        forecast_reciprocal_multiquadratic_three_port(s,p).unwrap()
    }
    fn order(s:[f64;3],p:[f64;3],ord:[usize;3])->([f64;3],[f64;3]) {
        let [x,y,z]=p;
        let m=[[0.,x,y],[x,0.,z],[y,z,0.]];
        (ord.map(|i|s[i]),PAIRS.map(|(i,j)|m[ord[i]][ord[j]]))
    }
    const PERMS:[[usize;3];6]=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];

    #[test]
    fn square_class_basis_collapses_products_and_rational_rescalings() {
        let (f,r)=Field::with_roots(&[n(2),n(3),n(150)]).unwrap();
        // sqrt(150) = 5 sqrt(2)sqrt(3), not a third independent generator.
        assert_eq!(f.product.len(),4);
        assert_eq!([r[0].0,r[1].0,r[2].0],[1,2,3]);
        assert_eq!(f.root(&r[2]),f.mul(&f.root(&r[0]),&f.root(&r[1])).scale(&n(5)));
        for ds in [[n(2),n(8),n(18)],[n(9),n(8),n(0)]] {
            assert_eq!(Field::with_roots(&ds).unwrap().0.product.len(),2);
        }
        assert_eq!(Field::with_roots(&[n(9),n(16),n(0)]).unwrap().0.product.len(),1);
        assert!(Field::with_roots(&[n(0),n(0),n(-1)]).is_err());
    }

    #[test]
    fn severe_cancellation_is_decided_beyond_root_enclosures() {
        let (f,r)=Field::with_roots(&[n(2),n(3),n(5)]).unwrap();
        let power=|mut x:Elem,mut k:usize|{
            let mut y=f.constant(one());
            while k>0 {
                if k&1!=0{y=f.mul(&y,&x);}
                x=f.mul(&x,&x);
                k>>=1;
            }
            y
        };
        let a=power(f.constant(n(1)).sub(&f.root(&r[0])),71);
        let b=power(f.constant(n(2)).sub(&f.root(&r[1])),35);
        let c=power(f.constant(n(3)).sub(&f.root(&r[2])),29);
        let x=f.mul(&f.mul(&a,&b),&c); // negative * positive * positive
        let (lo,hi)=f.enclose(&x.0);
        assert_eq!((lo.sign(),hi.sign()),(Less,Greater));
        assert_eq!(f.sign(&x),Less);
        assert_eq!(f.sign(&x.scale(&n(-1))),Greater);
        assert_eq!(f.sign(&x.sub(&x)),Equal);
    }

    #[test]
    fn true_rank_two_and_three_predictions_survive_all_relabelings() {
        // Adjacent doubles independently bracket direct high-precision
        // Gaussian inverses. Neither displayed endpoint equals the point.
        for (s,p,r,lo_bits) in [
            ([1.,1.,2.],[1.75,2.25,2.5],2,0x4005a6ca583fcbe5),
            ([1.5,2.25,3.25],[2.75,4.25,5.],3,0x40153202e4118051),
        ] {
            for perm in PERMS {
                let (s,p)=order(s,p,perm);
                let x=all(s,p);
                assert_eq!(x.status,Projected);
                assert_eq!(x.square_class_rank,Some(r));
                assert_eq!(x.effective_tree_compatible,Some(false));
                let [lo,hi]=[lo_bits,lo_bits+1].map(f64::from_bits);
                assert_eq!(x.triple_s,Some([Some(lo),Some(hi)]));
                assert_eq!(x.accepts_held_band([lo,lo]).unwrap(),Some(false));
                assert_eq!(x.accepts_held_band([hi,hi]).unwrap(),Some(false));
                assert_eq!(x.accepts_held_band([lo,hi]).unwrap(),Some(true));
            }
        }
    }

    #[test]
    fn independent_fields_do_not_turn_real_contradictions_into_valid_curves() {
        for (s,p,r,status) in [
            ([4.,3.,2.5],[6.75,4.5,3.5],3,NonPassiveAdmittance),
            ([3.5,3.75,4.],[4.,4.25,6.75],3,NotPositiveDefinite),
            ([1.,1.,2.],[1.5,2.,2.25],1,NonPassiveAdmittance),
            ([1.,1.,2.],[1.,2.25,2.5],2,NotPositiveDefinite),
        ] {
            for perm in PERMS {
                let (s,p)=order(s,p,perm);
                let x=all(s,p);
                assert_eq!((x.status,x.square_class_rank),(status,Some(r)));
                assert!(x.mutual_ohm.iter().all(Option::is_some));
                assert_eq!(x.accepts_held_band([1.,10.]).unwrap(),None);
                assert_eq!(x.triple_s,None);
            }
        }
    }

    #[test]
    fn square_normalization_handles_extreme_common_scales() {
        for exp in [-900,-450,450,900] {
            let scale=2f64.powi(exp);
            let x=all([1.5,2.25,3.25].map(|v|v*scale),
                      [2.75,4.25,5.].map(|v|v*scale));
            let expected=[0x40153202e4118051,0x40153202e4118052].map(|b|Some(f64::from_bits(b)*scale));
            assert_eq!((x.square_class_rank,x.triple_s),(Some(3),Some(expected)));
        }
    }

    #[test]
    fn exact_zero_shunts_and_aliased_rank_one_match_existing_modes() {
        use crate::iv_reciprocal_algebraic_port::forecast_reciprocal_algebraic_three_port;
        let tiny=f64::from_bits(1);
        for (s,p,rank) in [
            ([1.,0.5,1.],[1.,2.,1.5],0),([1.;3],[1.5;3],0),
            ([17480.,18354.,19320.],[22610.,22344.,21945.],0),
            ([1.,4.,5.],[4.75,5.5,6.25],1),
            ([1.,1.,2.],[2.,2.25,3.],1), // irrational Z, rational ABC=3.25
            ([tiny;3],[2.*tiny;3],0),
            ([f64::MAX/2.;3],[f64::MAX;3],0),
        ] {
            let x=all(s,p);
            let old=forecast_reciprocal_algebraic_three_port(s,p).unwrap();
            assert_eq!((x.status,x.square_class_rank),(Projected,Some(rank)));
            assert_eq!(x.triple_s,old.triple_s);
            assert_eq!(x.mutual_ohm,old.mutual_ohm);
            assert_eq!(x.effective_tree_compatible,old.effective_tree_compatible);
            assert_eq!(x.mutual_minimum_repeated,old.mutual_minimum_repeated);
        }
    }

    #[test]
    fn malformed_input_is_not_a_physical_contradiction() {
        for bad in [0.,-1.,f64::NAN,f64::INFINITY] {
            assert!(forecast_reciprocal_multiquadratic_three_port([1.,bad,2.],[2.;3]).is_err());
            assert!(forecast_reciprocal_multiquadratic_three_port([1.;3],[2.,bad,2.]).is_err());
        }
        let bad=all([1.,1.,2.],[2.25,2.25,2.5]);
        assert_eq!((bad.status,bad.square_class_rank),(IncompatiblePair,None));
        assert_eq!(bad.mutual_ohm,[None;3]);
        for y in [[0.,1.],[3.,2.],[f64::NAN,2.],[1.,f64::INFINITY]] {
            assert!(bad.accepts_held_band(y).is_err());
        }
    }
}
