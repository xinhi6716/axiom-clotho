//! Joint all-read prediction at a specified passive trunk resistance.
//!
//! Three fixed, unchanged ohmic leaves have positive finite private resistances.
//! The nested segment, if any, is nonnegative; every unselected leaf is open.
//! Inputs are same-port, same-bias, background-corrected positive conductance
//! boxes, with a missed pair explicitly absent. The model does not assume that
//! actual meter errors are independent: boxes can be outer relaxations of a
//! more restrictive measurement model. A feasible witness is conditional on
//! this box-and-tree model. It is not a measurement of the trunk or topology.
use crate::iv_forest_rational::Rat;
use crate::iv_shared_lead_tree::{TreeSupport, TREE_PAIR_ARMS};
use std::cmp::Ordering;

type Directed = [Option<f64>; 2];

/// Each bracket encloses one component of one constructive exact solution.
/// Independently picking displayed bracket edges is not the joint witness.
#[derive(Clone, Debug, PartialEq)]
pub struct ForestWitness {
    /// Three singleton conductances AFTER removing the specified common trunk.
    pub singleton_downstream_s: [Directed; 3],
    /// The combined nested branch AFTER removing the specified common trunk.
    pub nested_downstream_s: Directed,
    /// Its corresponding all-on prediction AT the terminal.
    pub triple_terminal_s: Directed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FixedForestForecast {
    /// Exact supports, in [AB,AC,BC] order by designated nested pair. A zero
    /// extra segment is allowed. Do not fill gaps by taking their convex hull.
    pub orientations: [Option<TreeSupport>; 3],
    pub witnesses: [Option<ForestWitness>; 3],
    /// Tested by enforcing zero extra resistance, not by counting orientations.
    pub star_compatible: bool,
}

// All polygon operations stay inside one ordered field. A rational trunk
// uses Rat directly; a point cross can instead supply an algebraic trunk.
// Lifting constants into the *same* field prevents any rounding at a pole,
// on a strict face, or during Fourier–Motzkin elimination.
pub(crate) trait ForestScalar: Clone + Ord {
    fn lift(&self, rational: Rat) -> Self;
    fn add(&self, other: &Self) -> Self;
    fn sub(&self, other: &Self) -> Self;
    fn mul(&self, other: &Self) -> Self;
    fn div(&self, other: &Self) -> Self;
    fn int(&self, n: i64) -> Self { self.lift(Rat::from_i64(n)) }
}
impl ForestScalar for Rat {
    fn lift(&self, rational: Rat) -> Self { rational }
    fn add(&self, other: &Self) -> Self { Rat::add(self,other) }
    fn sub(&self, other: &Self) -> Self { Rat::sub(self,other) }
    fn mul(&self, other: &Self) -> Self { Rat::mul(self,other) }
    fn div(&self, other: &Self) -> Self { Rat::div(self,other) }
}

#[derive(Clone, Debug)]
pub(crate) struct ExactSupport<T=Rat> {
    pub(crate) lower: T,
    pub(crate) upper: Option<T>,
    pub(crate) lower_attained: bool,
    pub(crate) upper_attained: bool,
}

pub(crate) fn validate_input(
    singles: &[[f64;2];3], pairs: &[Option<[f64;2]>;3],
) -> Result<(),String> {
    if pairs.iter().flatten().count() < 2 {
        return Err("forest forecast requires three singles and at least two named pair bands".into());
    }
    if singles.iter().chain(pairs.iter().flatten()).any(|&[lo,hi]|
        !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > hi) {
        return Err("forest readings must be finite, ordered, positive conductance bands".into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Band<T=Rat> { lo: T, hi: Option<T> }

// Φ_r(g)=g/(1-rg), increasing in both coordinates on its physical domain.
// An upper bound touching the pole has no finite downstream upper bound;
// a lower bound touching it makes the entire box physically impossible.
fn deembed<T:ForestScalar>(raw: [f64;2], rl: &T, rh: &T) -> Option<Band<T>> {
    let f = |g:f64, r:&T| {
        let g=r.lift(Rat::from_f64(g));
        let d=r.int(1).sub(&r.mul(&g));
        (d > r.int(0)).then(||g.div(&d))
    };
    Some(Band{lo:f(raw[0],rl)?,hi:f(raw[1],rh)})
}

fn embed<T:ForestScalar>(z:&T,r:&T)->T { z.div(&r.int(1).add(&r.mul(z))) }

pub(crate) fn map_terminal<T:ForestScalar>(s:&ExactSupport<T>,rl:&T,rh:&T)->ExactSupport<T> {
    let (upper,upper_attained)=match &s.upper {
        Some(z)=>(Some(embed(z,rl)),s.upper_attained),
        None if rl > &rl.int(0) => (Some(rl.int(1).div(rl)),false),
        None => (None,false),
    };
    ExactSupport{lower:embed(&s.lower,rh),upper,lower_attained:s.lower_attained,upper_attained}
}

#[derive(Clone)]
struct Row<T> { c:i8,z:i8,rhs:T,strict:bool } // c*C+z*Z <= rhs, or <
struct Polygon<T> { rows:Vec<Row<T>>, zero:T }
impl<T:ForestScalar> Polygon<T> {
    fn add(&mut self,c:i8,z:i8,rhs:T,strict:bool) {
        self.rows.push(Row{c,z,rhs,strict});
    }
    fn project(&self)->Option<ExactSupport<T>> {
        let mut out=ExactSupport{lower:self.zero.clone(),upper:None,lower_attained:true,upper_attained:false};
        // The coefficient of C is always -1, 0 or +1; eliminating C needs
        // only additions. A strict input face makes a derived face strict.
        for a in &self.rows {
            if a.c==0 && !out.cut(a.z,&a.rhs,a.strict) {return None;}
            if a.c != -1 {continue;}
            for b in &self.rows {
                if b.c==1 && !out.cut(a.z+b.z,&a.rhs.add(&b.rhs),a.strict||b.strict) {
                    return None;
                }
            }
        }
        Some(out)
    }
    fn conditional_c(&self,z:&T)->Option<T> {
        let mut span=ExactSupport{lower:self.zero.clone(),upper:None,lower_attained:true,upper_attained:false};
        for row in &self.rows {
            let rhs=match row.z {0=>row.rhs.clone(),1=>row.rhs.sub(z),-1=>row.rhs.add(z),_=>unreachable!()};
            if !span.cut(row.c,&rhs,row.strict) {return None;}
        }
        Some(span.member())
    }
}

impl<T:ForestScalar> ExactSupport<T> {
    fn cut(&mut self,coef:i8,rhs:&T,strict:bool)->bool {
        if coef==0 {return if strict {rhs>&rhs.int(0)} else {rhs>=&rhs.int(0)};}
        let v=match coef {
            1=>rhs.clone(),
            -1=>rhs.int(0).sub(rhs),
            _=>rhs.div(&rhs.int(i64::from(coef))),
        };
        if coef>0 {
            match self.upper.as_ref().map(|u|v.cmp(u)) {
                None|Some(Ordering::Less)=>{self.upper=Some(v);self.upper_attained=!strict;}
                Some(Ordering::Equal)=>self.upper_attained &= !strict,
                _=>{}
            }
        } else {
            match v.cmp(&self.lower) {
                Ordering::Greater=>{self.lower=v;self.lower_attained=!strict;}
                Ordering::Equal=>self.lower_attained &= !strict,
                _=>{}
            }
        }
        self.upper.as_ref().map_or(true,|u|self.lower<*u || (self.lower==*u && self.lower_attained && self.upper_attained))
    }
    fn member(&self)->T {
        if self.lower_attained {return self.lower.clone();}
        match &self.upper {
            Some(h)=>self.lower.add(h).div(&self.lower.int(2)),
            None=>self.lower.add(&self.lower.int(1)),
        }
    }
}

struct Domain<T=Rat> { p:Polygon<T>,x:Band<T>,y:Band<T>,ac:Band<T>,bc:Band<T> }

fn build<T:ForestScalar>(
    singles:&[[f64;2];3], pairs:&[Option<[f64;2]>;3],h:usize,rl:&T,rh:&T,star:bool,
)->Option<Domain<T>>{
    let [i,j]=TREE_PAIR_ARMS[h]; let k=3-i-j;
    let x=deembed(singles[i],rl,rh)?; let y=deembed(singles[j],rl,rh)?;
    let c=deembed(singles[k],rl,rh)?;
    let mask=|n:usize|match pairs[n] {
        Some(raw)=>deembed(raw,rl,rh),
        None=>Some(Band{lo:rl.int(0),hi:None}), // no measurement; passive constraints still apply
    };
    let w=mask(h)?;
    let pair_slot=|a:usize,b:usize|match a.min(b){0=>a.max(b)-1,_=>2};
    let ac=mask(pair_slot(i,k))?; let bc=mask(pair_slot(j,k))?;
    let mut p=Polygon{rows:Vec::with_capacity(22),zero:rl.int(0)};
    let neg=|v:&T|rl.int(0).sub(v);
    // X∩(AC-C) and Y∩(BC-C) must both be nonempty.
    p.add(-1,0,neg(&c.lo),false);
    if let Some(t)=&c.hi{p.add(1,0,t.clone(),false);}
    for (arm,cross) in [(&x,&ac),(&y,&bc)] {
        if let Some(u)=&arm.hi{p.add(-1,0,u.sub(&cross.lo),false);}
        if let Some(u)=&cross.hi{p.add(1,0,u.sub(&arm.lo),false);}
    }

    // Z=W+C. Equipped with strictly positive private leaves, a nested pair
    // admittance W is feasible exactly on (max(X,Y),X+Y]. The limiting
    // value max(X,Y) is unattainable; W=X+Y is the star. At fixed C the two
    // leaf ranges are intervals, so their upper sum and strict lower max are
    // jointly necessary and sufficient. This remains valid with an unobserved
    // pair or an infinite upper aperture.
    p.add(1,-1,neg(&w.lo),false);
    if let Some(u)=&w.hi{p.add(-1,1,u.clone(),false);}
    for (arm,cross) in [(&x,&ac),(&y,&bc)] {
        p.add(1,-1,neg(&arm.lo),true);
        p.add(0,-1,neg(&cross.lo),true);
    }
    if let (Some(a),Some(b))=(&x.hi,&y.hi){p.add(-1,1,a.add(b),false);}
    if let (Some(a),Some(b))=(&x.hi,&bc.hi){p.add(0,1,a.add(b),false);}
    if let (Some(a),Some(b))=(&y.hi,&ac.hi){p.add(0,1,a.add(b),false);}
    if let (Some(a),Some(b))=(&ac.hi,&bc.hi){p.add(1,1,a.add(b),false);}

    // W=X+Y is also bounded below by the sum of the two lower ends.
    if star {
        p.add(1,-1,neg(&x.lo.add(&y.lo)),false);
        p.add(0,-1,neg(&x.lo.add(&bc.lo)),false);
        p.add(0,-1,neg(&y.lo.add(&ac.lo)),false);
        p.add(-1,-1,neg(&ac.lo.add(&bc.lo)),false);
    }
    Some(Domain{p,x,y,ac,bc})
}

/// With distinct rl,rh this is a rigorous *outer* downstream projection for
/// the full trunk slab, not a feasibility witness at an unspecified r.
pub(crate) fn transform_orientation<T:ForestScalar>(
    singles:&[[f64;2];3],pairs:&[Option<[f64;2]>;3],h:usize,rl:&T,rh:&T,star:bool,
)->Option<ExactSupport<T>>{
    build(singles,pairs,h,rl,rh,star)?.p.project()
}

// Build one jointly realizable configuration before rendering any component.
// When requested, evaluate an additional terminal pair on this very witness.
fn witness(d:&Domain,span:&ExactSupport,h:usize,r:&Rat,pair:Option<usize>)->(ForestWitness,Option<Directed>) {
    let z=span.member();
    let c=d.p.conditional_c(&z).expect("feasible projected z has a c witness");
    let w=z.sub(&c);
    let max_lower=|a:&Band,cross:&Band|a.lo.clone().max(cross.lo.sub(&c));
    let xl=max_lower(&d.x,&d.ac); let yl=max_lower(&d.y,&d.bc);
    let (x,y)=if xl.add(&yl)>=w {(xl,yl)} else {
        // Find x+y=w within both conditional leaf intervals. Other leaf's
        // positive lower bound keeps each chosen leaf strictly below w.
        let mut x=xl;
        if let Some(u)=&d.y.hi{x=x.max(w.sub(u));}
        if let Some(u)=&d.bc.hi{x=x.max(w.sub(&u.sub(&c)));}
        let y=w.sub(&x); (x,y)
    };
    let [i,j]=TREE_PAIR_ARMS[h];
    let mut singleton_downstream_s=[[None;2];3];
    singleton_downstream_s[i]=x.bracket(); singleton_downstream_s[j]=y.bracket();
    singleton_downstream_s[3-i-j]=c.bracket();
    let terminal_pair=pair.map(|slot| {
        let downstream=if slot==h { w.clone() } else if TREE_PAIR_ARMS[slot].contains(&i) {
            x.add(&c)
        } else { y.add(&c) };
        embed(&downstream,r).bracket()
    });
    (ForestWitness{singleton_downstream_s,nested_downstream_s:w.bracket(),triple_terminal_s:embed(&z,r).bracket()},terminal_pair)
}

// Intersect the held terminal triple with the polygon in its original
// downstream Z coordinate; selecting the default pre-score witness, or
// post-hoc choosing separate rendered coordinates, is not sufficient.
pub(crate) fn fixed_held_orientation(
    singles:&[[f64;2];3], pairs:&[Option<[f64;2]>;3], nested:usize,
    r:&Rat, pair:usize, held_triple:[f64;2],
)->Option<(ForestWitness,Directed)> {
    let mut domain=build(singles,pairs,nested,r,r,false)?;
    let guard=deembed(held_triple,r,r)?;
    domain.p.add(0,-1,Rat::from_i64(0).sub(&guard.lo),false);
    if let Some(hi)=guard.hi { domain.p.add(0,1,hi,false); }
    let span=domain.p.project()?;
    let (w,p)=witness(&domain,&span,nested,r,Some(pair));
    Some((w,p.expect("requested pair was evaluated on the same witness")))
}

/// Condition on one externally supplied finite nonnegative trunk. Positive
/// finite observations below their trunk poles may remain feasible even when
/// a supplied upper band edge itself crosses the pole. Partial feasibility
/// is modeled explicitly, never by treating an endpoint or midpoint as truth.
pub fn forecast_fixed_trunk(
    singles_s:[[f64;2];3],pairs_s:[Option<[f64;2]>;3],trunk_ohm:f64,
)->Result<FixedForestForecast,String>{
    validate_input(&singles_s,&pairs_s)?;
    if !trunk_ohm.is_finite() || trunk_ohm<0.0 {return Err("invalid passive trunk resistance".into());}
    let r=Rat::from_f64(trunk_ohm);
    let mut out=FixedForestForecast{orientations:[None,None,None],witnesses:[None,None,None],
        star_compatible:transform_orientation(&singles_s,&pairs_s,0,&r,&r,true).is_some()};
    for h in 0..3 {
        let Some(d)=build(&singles_s,&pairs_s,h,&r,&r,false) else {continue;};
        let Some(s)=d.p.project() else {continue;};
        out.witnesses[h]=Some(witness(&d,&s,h,&r,None).0);
        let t=map_terminal(&s,&r,&r);
        // Finite raw singles cap every triple at r=0; r>0 caps it by 1/r.
        let upper=t.upper.as_ref().expect("fixed trunk bounds finite terminal conductance");
        out.orientations[h]=Some(TreeSupport{lower_s:t.lower.bracket(),upper_s:upper.bracket(),
            lower_attained:t.lower_attained,upper_attained:t.upper_attained});
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(x:f64)->[f64;2]{[x,x]}
    fn read(x:f64)->Option<[f64;2]>{Some(at(x))}
    fn exact(s:&TreeSupport,l:f64,u:f64,lc:bool,uc:bool) {
        assert_eq!(s.lower_s,[Some(l);2]); assert_eq!(s.upper_s,[Some(u);2]);
        assert_eq!((s.lower_attained,s.upper_attained),(lc,uc));
    }

    #[test]
    fn uncertain_singles_can_support_two_orientations_but_no_star() {
        let f=forecast_fixed_trunk([at(1.),[1.5,2.],[1.5,2.]],[read(2.5),read(2.5),read(3.5)],0.).unwrap();
        assert!(!f.star_compatible);
        assert!(f.orientations[2].is_none() && f.witnesses[2].is_none());
        // AB-nested: A=1, B=2, C=1.5, AB=2.5. AC-nested exchanges B,C.
        for (h,vals) in [(0,[1.,2.,1.5]),(1,[1.,1.5,2.])] {
            exact(f.orientations[h].as_ref().unwrap(),4.,4.,true,true);
            let w=f.witnesses[h].as_ref().unwrap();
            assert_eq!(w.singleton_downstream_s,vals.map(|v|[Some(v);2]));
            assert_eq!(w.nested_downstream_s,[Some(2.5);2]);
            assert_eq!(w.triple_terminal_s,[Some(4.);2]);
        }
    }
    #[test]
    fn open_lower_in_a_missing_pair_is_not_a_physical_witness() {
        let f=forecast_fixed_trunk([at(1.),at(2.),at(1.)],[read(3.),read(2.),None],0.).unwrap();
        exact(f.orientations[2].as_ref().unwrap(),3.,4.,false,true);
        for o in &f.orientations[..2] {exact(o.as_ref().unwrap(),4.,4.,true,true);}
        assert!(f.star_compatible);
        let w=f.witnesses[2].as_ref().unwrap();
        assert_eq!(w.triple_terminal_s,[Some(3.5);2]);
        assert_eq!(w.nested_downstream_s,[Some(2.5);2]);
    }
    #[test]
    fn upper_touching_the_pole_is_not_a_finite_downstream_bound() {
        let f=forecast_fixed_trunk([[0.5,1.];3],[Some([0.5,1.]);3],1.).unwrap();
        // Minimum after selecting a nested group is the limit of two 1 S
        // downstream groups in parallel, before adding the 1-ohm return.
        let two=Rat::from_i64(2); let three=Rat::from_i64(3);
        for o in &f.orientations {
            let s=o.as_ref().unwrap(); assert!(!s.lower_attained && !s.upper_attained);
            assert_eq!(s.lower_s,two.div(&three).bracket()); assert_eq!(s.upper_s,[Some(1.);2]);
            assert!(!s.contains(1.) && s.contains(0.75));
        }
        assert!(f.star_compatible);
        // If an observed LOWER bound reaches the pole, no finite tree exists.
        let bad=forecast_fixed_trunk([at(1.),[0.5,1.],[0.5,1.]],[Some([0.5,1.]);3],1.).unwrap();
        assert!(!bad.star_compatible && bad.orientations.iter().all(Option::is_none));
    }
    #[test]
    fn joint_domain_rejects_each_pair_fitting_different_singleton_choices() {
        let f=forecast_fixed_trunk([[0.75,1.];3],[read(2.),read(2.),read(1.)],0.).unwrap();
        // First two pairs force all relevant singles to one if assigned
        // cross or nested. BC cannot equal its largest singleton.
        assert!(!f.star_compatible && f.orientations.iter().all(Option::is_none));
    }
    #[test]
    fn interior_maximum_from_opposing_shared_c_faces() {
        // On AB designation, feasible C∈[1,3], x,y∈[1,3], AC=BC=4.
        // Here W<=3 makes the maximal Z=min(C+3,8-C) achieve its
        // maximum at the genuine interior kink C=2.5, Z=5.5.
        let f=forecast_fixed_trunk([[1.,3.];3],[Some([1.,3.]),read(4.),read(4.)],0.).unwrap();
        let s=f.orientations[0].as_ref().unwrap();
        exact(s,4.,5.5,false,true);
    }
    #[test]
    fn nonphysical_input_and_absent_read_are_distinct() {
        let p=[read(1.5);3]; let g=[at(1.);3];
        for r in [f64::NAN,f64::INFINITY,-1.] {assert!(forecast_fixed_trunk(g,p,r).is_err());}
        assert!(forecast_fixed_trunk(g,[read(2.),None,None],0.).is_err());
        assert!(forecast_fixed_trunk(g,[read(1.5),Some([1.5,1.25]),None],0.).is_err());
        assert!(forecast_fixed_trunk([at(0.),at(1.),at(1.)],p,0.).is_err());
        // Valid positive bands but incompatible geometry are not parse failures.
        let q=forecast_fixed_trunk(g,[read(0.5);3],0.).unwrap();
        assert!(q.orientations.iter().all(Option::is_none));
    }
}
