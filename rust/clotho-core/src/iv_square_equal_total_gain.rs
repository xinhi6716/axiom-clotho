//! Matched *total* current contrast, without individual-path de-embedding.
//!
//! At the same attained signed total current q, two arrays of m and n copies
//! have reference currents qu/m and qu/n, where u=1/g>0 is one common
//! reciprocal absolute mean gain. Their terminal difference is
//! f(qu/m)-f(qu/n): a common additive fixture H(q) cancels, including any
//! nonlinear term. Equal per-cell current, equal nominal commands, or one
//! generic SHORT do not qualify this cancellation. For the reference singleton
//! use x=q (not qu): its gain sets the scale; only arrays use qu/m.
//!
//! For each reference coordinate x=b+a u introduce y=f(x); for each total q one
//! z_q=-H(q). Raw Cartesian voltage bands give L <= y_a-z_q <= U. For
//! adjacent ordered coordinates impose s Δx <= Δy <= t Δx. All are
//! difference constraints with affine right sides in u. A negative cycle
//! gives a necessary affine cut; feasible potentials at both surviving ends
//! prove attainment throughout by convexity. Piecewise-linear interpolation
//! extends each witness to one common inverse law on its certified domain.
//! Distinct totals share one otherwise unrestricted H, not a fitted odd cubic.
//! If the physical H must obey further cross-current constraints (or voltage
//! errors are correlated), the reported sets are outer, not sharp for that
//! smaller family. A singleton can exchange order with a scaled array as u
//! varies: this solver reports HOLD for an interior order change, not a
//! contradiction. Ties at closed endpoints are supported. No absolute
//! voltage gauge or physical route is identified.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::LeadCouponBand;

type Span = [Rat; 2];
fn z() -> Rat { Rat::from_i64(0) }
fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { z().sub(x) }
fn valid(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0] <= b[1] }
fn show(x: &Span) -> LeadCouponBand {
    LeadCouponBand { lower: x[0].bracket(), upper: x[1].bracket() }
}
fn covers(domain: &Span, prior: &Span, a: &Line) -> bool {
    prior.iter().all(|u| { let x = a.at(u); domain[0] <= x && x <= domain[1] })
}
fn overlaps(x: &Span, b: [f64; 2]) -> bool { x[0] <= f(b[1]) && f(b[0]) <= x[1] }
fn coord(q: &Rat, n: u32) -> Line {
    if n==1 { Line{c:q.clone(),k:z()} }
    else { Line{c:z(),k:q.div(&Rat::from_i64(i64::from(n)))} }
}

#[derive(Clone, Copy, Debug)]
pub struct EqualTotalSpec {
    /// Independently specified closed positive prior for u=1/g (not g).
    pub reciprocal_gain: [f64; 2],
    pub inverse_slope_v_per_a: [f64; 2],
    pub reference_domain_a: [f64; 2],
    /// Same actual additive route and sense plane across both multiplicities.
    pub common_route_qualified: bool,
    /// Reference singleton independently fixes x=q at unit gain. Each array
    /// branch scales its law; x=qu/m requires one absolute mean gain common
    /// across arrays and q, not inferred from balanced relative fractions.
    pub sharing_law_qualified: bool,
    pub common_state_qualified: bool,
    /// Each supplied signed current is an attained, co-registered exact value;
    /// unpaired aperture/interval overlap or equal digital commands do not suffice.
    pub current_aperture_qualified: bool,
    /// Prior, branch, slope bounds and domain independently qualified.
    pub inverse_bounds_qualified: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct EqualTotalPair {
    pub copies: [u32; 2],
    pub achieved_total_a: [f64; 2],
    /// Measured terminal bands on the two actual routes, in the order of copies.
    pub terminal_v: [[f64; 2]; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqualTotalStatus { Feasible, Incompatible, Hold }

#[derive(Clone, Debug)]
struct Read { q: Rat, a: [Line; 2], v: [Span; 2] }

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Line { c: Rat, k: Rat }
impl Line {
    fn zero() -> Self { Self { c:z(), k:z() } }
    fn at(&self, u: &Rat) -> Rat { self.c.add(&self.k.mul(u)) }
    fn plus(&self, rhs: &Self) -> Self { Self { c:self.c.add(&rhs.c), k:self.k.add(&rhs.k) } }
    fn minus(&self, rhs:&Self) -> Self {Self{c:self.c.sub(&rhs.c),k:self.k.sub(&rhs.k)}}
}

#[derive(Clone, Debug)]
struct Edge { from: usize, to: usize, line: Line }
#[derive(Clone, Debug)]
struct Graph { a: Vec<Line>, q: Vec<Rat>, e: Vec<Edge> }
impl Graph {
    fn new(reads: &[Read], slope: &Span, extra: &[Line], support:&Span) -> Option<Self> {
        let mut a = extra.to_vec();
        let mut q = Vec::new();
        for p in reads { a.extend(p.a.iter().cloned()); q.push(p.q.clone()); }
        a.sort(); a.dedup(); q.sort(); q.dedup();
        let mut e = Vec::new();
        let mut add = |from, to, c, k| e.push(Edge { from, to, line:Line{c,k} });
        // Keep node IDs canonical even if x's meet at one extremal gain.
        let mid=support[0].add(&support[1]).div(&Rat::from_i64(2));
        let mut order:Vec<_>=(0..a.len()).collect();order.sort_by_key(|&i|a[i].at(&mid));
        for w in order.windows(2) {
            let (i,j)=(w[0],w[1]);let d=a[j].minus(&a[i]);
            if support.iter().any(|u|d.at(u)<z()){return None;}
            add(i,j,d.c.mul(&slope[1]),d.k.mul(&slope[1]));
            add(j,i,neg(&d.c.mul(&slope[0])),neg(&d.k.mul(&slope[0])));
        }
        for p in reads {
            let j = a.len()+q.binary_search(&p.q).unwrap();
            for t in 0..2 {
                let i = a.binary_search(&p.a[t]).unwrap();
                add(j, i, p.v[t][1].clone(), z());
                add(i, j, neg(&p.v[t][0]), z());
            }
        }
        Some(Self { a, q, e })
    }
    fn size(&self) -> usize { self.a.len()+self.q.len() }
    // Super-source Bellman-Ford: either exact attainable vertex potentials,
    // or a cycle whose affine sum is strictly negative at this u.
    fn check(&self, u: &Rat) -> Check {
        let n=self.size();
        let weights:Vec<_>=self.e.iter().map(|e|e.line.at(u)).collect();
        let mut d=vec![z();n]; let mut prev=vec![None;n];
        for pass in 0..n {
            let mut last=None;
            for (j,e) in self.e.iter().enumerate() {
                let cand=d[e.from].add(&weights[j]);
                if cand<d[e.to] { d[e.to]=cand; prev[e.to]=Some(j); last=Some(e.to); }
            }
            let Some(mut v)=last else { return Check::Witness(d); };
            if pass+1<n { continue; }
            for _ in 0..n {
                let Some(j)=prev[v] else { return Check::Hold; }; v=self.e[j].from;
            }
            let start=v; let mut h=Line::zero();
            for _ in 0..n {
                let Some(j)=prev[v] else { return Check::Hold; };
                h=h.plus(&self.e[j].line); v=self.e[j].from;
                if v==start {
                    return if h.at(u)<z() { Check::Cut(h) } else { Check::Hold };
                }
            }
        }
        Check::Hold
    }

    // Tight global upper support line of y_to-y_from at u. A shortest path
    // is feasible as a difference-potential extremum since the graph is
    // connected and u has already been certified. Its affine cost at other
    // u remains an upper bound even when its own path ceases to be shortest.
    fn shortest(&self, from:usize, to:usize, u:&Rat) -> Option<Line> {
        let weights:Vec<_>=self.e.iter().map(|e|e.line.at(u)).collect();
        let mut d=vec![None;self.size()]; let mut h=vec![Line::zero();self.size()];
        d[from]=Some(z());
        for _ in 1..self.size() {
            let mut changed=false;
            for (j,e) in self.e.iter().enumerate() {
                let Some(v)=d[e.from].as_ref() else {continue};
                let cand=v.add(&weights[j]);
                if d[e.to].as_ref().map_or(true,|old| cand<*old) {
                    d[e.to]=Some(cand); h[e.to]=h[e.from].plus(&e.line); changed=true;
                }
            }
            if !changed {break;}
        }
        d[to].as_ref().map(|_|h[to].clone())
    }

    // Maximise the concave lower envelope of all affine path costs without
    // assuming its maximum is a gain endpoint. Two supporting lines of
    // opposite slope bound the next candidate; strict slack supplies a new
    // upper tangent. Budget exhaustion cannot be reported as exclusion.
    fn max_difference(&self, from:usize, to:usize, u:&Span) -> Option<(Rat,Rat)> {
        let mut l=self.shortest(from,to,&u[0])?;
        if u[0]==u[1] || l.k<=z() {return Some((l.at(&u[0]),u[0].clone()));}
        let mut r=self.shortest(from,to,&u[1])?;
        if r.k>=z() {return Some((r.at(&u[1]),u[1].clone()));}
        for _ in 0..256 {
            let x=r.c.sub(&l.c).div(&l.k.sub(&r.k));
            if x<u[0] || x>u[1] {return None;}
            let cut=self.shortest(from,to,&x)?;
            let val=cut.at(&x);
            if val==l.at(&x) || cut.k==z() {return Some((val,x));}
            if cut.k>z() {l=cut;} else {r=cut;}
        }
        None
    }
}
enum Check { Witness(Vec<Rat>), Cut(Line), Hold }

#[derive(Clone, Debug)]
pub struct EqualTotalFit {
    pub status: EqualTotalStatus,
    pub reason: &'static str,
    outer: Option<Span>,
    support: Option<Span>,
    reads: Vec<Read>,
    slope: Span,
    domain: Span,
    witness: Option<[Vec<Rat>;2]>,
}

/// Project all matched-total calibration records into u. In contrast to the
/// pairwise relaxation, even overlapping secants must use the same local
/// trajectory; repeated totals or reference currents have one shared node.
/// Empty means mathematical contradiction only for the qualified input class.
pub fn fit_equal_total_gain(spec:&EqualTotalSpec, pairs:&[EqualTotalPair]) -> Result<EqualTotalFit,String> {
    if pairs.is_empty() || pairs.len()>16 || !valid(spec.reciprocal_gain) || spec.reciprocal_gain[0]<=0.
        || !valid(spec.inverse_slope_v_per_a) || spec.inverse_slope_v_per_a[0]<=0.
        || !valid(spec.reference_domain_a) {
        return Err("need 1..16 raw pairs, positive gain and slope bounds, and a finite ordered domain".into());
    }
    let prior=spec.reciprocal_gain.map(f); let slope=spec.inverse_slope_v_per_a.map(f);
    let domain=spec.reference_domain_a.map(f);
    let mut matched=true; let mut identifiable=true;
    let mut reads=Vec::with_capacity(pairs.len());
    for p in pairs {
        if p.copies.contains(&0) || !p.achieved_total_a.iter().all(|x|x.is_finite())
            || !p.terminal_v.into_iter().all(valid) {
            return Err("need positive actual copy counts, finite achieved totals and ordered voltage bands".into());
        }
        matched &= p.achieved_total_a[0]==p.achieved_total_a[1];
        identifiable &= p.achieved_total_a[0]!=0. && p.copies[0]!=p.copies[1];
        let q=f(p.achieved_total_a[0]);
        let a=p.copies.map(|n|coord(&q,n));
        reads.push(Read{q,a,v:p.terminal_v.map(|b|b.map(f))});
    }
    let mut out=EqualTotalFit{status:EqualTotalStatus::Hold,reason:"unqualified_route_state_current_or_law",
        outer:None,support:None,reads,slope,domain,witness:None};
    if !(spec.common_route_qualified && spec.sharing_law_qualified && spec.common_state_qualified
        && spec.current_aperture_qualified && spec.inverse_bounds_qualified) {return Ok(out);}
    if !matched {out.reason="achieved_total_currents_differ";return Ok(out);}
    if !identifiable {out.reason="zero_total_or_equal_copy_counts";return Ok(out);}
    if !out.reads.iter().flat_map(|p|&p.a).all(|a|covers(&out.domain,&prior,a)) {
        out.reason="inverse_domain_does_not_cover_prior";return Ok(out);
    }
    let mut u=prior;
    for p in &out.reads {
        let dx=p.a[0].minus(&p.a[1]);
        let (d0,d1)=(p.v[0][0].sub(&p.v[1][1]),p.v[0][1].sub(&p.v[1][0]));
        // Dy=secant*Dx, secant positive. Union over Dy and secant is one
        // signed continuous interval, even when the terminal bands overlap.
        let low=d0.div(&out.slope[0]).min(d0.div(&out.slope[1]));
        let high=d1.div(&out.slope[0]).max(d1.div(&out.slope[1]));
        let mut b=[low.sub(&dx.c).div(&dx.k),high.sub(&dx.c).div(&dx.k)];b.sort();
        u[0]=u[0].clone().max(b[0].clone());u[1]=u[1].clone().min(b[1].clone());
    }
    if u[0]>u[1] {
        out.status=EqualTotalStatus::Incompatible;out.reason="independent_secants_incompatible";return Ok(out);
    }
    out.outer=Some(u.clone());
    let Some(graph)=Graph::new(&out.reads,&out.slope,&[],&u) else {
        out.reason="reference_order_changes_inside_secant_support";return Ok(out);
    };
    let mut checked=[None,None];
    for _ in 0..256 {
        let mut cut=None;
        for side in 0..2 {
            if checked[side].is_some(){continue;}
            match graph.check(&u[side]) {
                Check::Witness(w)=>checked[side]=Some(w),
                Check::Cut(b)=>{cut=Some(b);break;}
                Check::Hold=>{out.reason="unresolved_feasibility_certificate";return Ok(out);}
            }
        }
        let Some(h)=cut else {
            out.status=EqualTotalStatus::Feasible;out.reason="one_inverse_and_one_drop_per_attained_total";
            out.support=Some(u);out.witness=Some(checked.map(|v|v.unwrap()));return Ok(out);
        };
        if h.k>z() {let bound=neg(&h.c).div(&h.k); if bound>u[0] {u[0]=bound;checked[0]=None;}}
        else if h.k<z() {let bound=neg(&h.c).div(&h.k); if bound<u[1] {u[1]=bound;checked[1]=None;}}
        if h.k==z() || u[0]>u[1] {
            out.status=EqualTotalStatus::Incompatible;out.reason="no_common_inverse_or_matched_drop";return Ok(out);
        }
    }
    out.reason="affine_cycle_budget";Ok(out)
}

/// A gauge-dependent decomposition at one endpoint. Two neighbors per exact
/// number, never measurement uncertainties. Local + fixture reproduces a raw
/// terminal inside the acquired voltage interval.
#[derive(Clone,Debug,PartialEq)]
pub struct EqualTotalReadWitness {
    pub reference_current_a: [Option<f64>;2],
    pub local_v: [Option<f64>;2],
    pub fixture_v: [Option<f64>;2],
    pub terminal_v: [Option<f64>;2],
}

impl EqualTotalFit {
    /// Necessary set if each paired secant may choose its own independent
    /// slope. Can be nonempty when the common-curve set is empty.
    pub fn independent_secant_u(&self)->Option<LeadCouponBand>{self.outer.as_ref().map(show)}
    pub fn reciprocal_gain_support(&self)->Option<LeadCouponBand>{self.support.as_ref().map(show)}
    pub fn endpoint_cf(&self,end:usize)->Option<(bool,Vec<String>)>{Some(cf(self.support.as_ref()?.get(end)?))}
    pub fn allows_reciprocal_gain(&self,band:[f64;2])->Result<Option<bool>,String>{
        if !valid(band) || band[0]<=0. {return Err("need a finite positive reciprocal-gain band".into());}
        Ok(self.support.as_ref().map(|u|overlaps(u,band)))
    }
    pub fn read_witness(&self, end:usize, pair:usize, side:usize)->Option<EqualTotalReadWitness>{
        let u=self.support.as_ref()?.get(end)?;
        let w=self.witness.as_ref()?.get(end)?;
        let raw=self.reads.get(pair)?;let a=raw.a.get(side)?;
        let graph=Graph::new(&self.reads,&self.slope,&[],self.support.as_ref()?)?;
        let y=&w[graph.a.binary_search(a).ok()?];
        let drop=neg(&w[graph.a.len()+graph.q.binary_search(&raw.q).ok()?]);
        Some(EqualTotalReadWitness{reference_current_a:a.at(u).bracket(),local_v:y.bracket(),
            fixture_v:drop.bracket(),terminal_v:y.add(&drop).bracket()})
    }

    /// Predict the raw m-minus-n terminal *difference* at a known achieved
    /// total, without either held voltage. Both readings must have the same
    /// registered current, law, plane, state and route; qualification is not
    /// inherited for new measurements. No absolute H(q) is needed.
    pub fn predict_contrast(&self, copies:[u32;2], achieved_total_a:[f64;2], qualified:bool)
        -> Result<EqualTotalPrediction,String> {
        if copies.contains(&0) || !achieved_total_a.iter().all(|x|x.is_finite()) {
            return Err("need actual positive copy counts and finite achieved currents".into());
        }
        let mut pred=EqualTotalPrediction{status:self.status,reason:self.reason,v:None,u:None};
        let Some(bounds)=self.support.as_ref() else {return Ok(pred);};
        pred.status=EqualTotalStatus::Hold;
        if !qualified || copies[0]==copies[1] || achieved_total_a[0]!=achieved_total_a[1] || achieved_total_a[0]==0. {
            pred.reason="new_matched_contrast_unqualified";return Ok(pred);
        }
        let q=f(achieved_total_a[0]);let a=copies.map(|n|coord(&q,n));
        if !a.iter().all(|p|covers(&self.domain,bounds,p)) {
            pred.reason="new_current_outside_inverse_domain";return Ok(pred);
        }
        let Some(graph)=Graph::new(&self.reads,&self.slope,&a,bounds) else {
            pred.reason="new_reference_order_changes_inside_gain_support";return Ok(pred);
        };
        let [i,j]=a.map(|p|graph.a.binary_search(&p).unwrap());
        let Some((minus_lo,ul))=graph.max_difference(i,j,bounds) else {pred.reason="contrast_path_budget";return Ok(pred);};
        let Some((hi,uh))=graph.max_difference(j,i,bounds) else {pred.reason="contrast_path_budget";return Ok(pred);};
        pred.status=EqualTotalStatus::Feasible;pred.reason="sharp_common_curve_terminal_contrast";
        pred.v=Some([neg(&minus_lo),hi]);pred.u=Some([ul,uh]);Ok(pred)
    }
}

#[derive(Clone,Debug)]
pub struct EqualTotalPrediction {
    pub status: EqualTotalStatus,
    pub reason: &'static str,
    v: Option<Span>,
    u: Option<Span>,
}
impl EqualTotalPrediction {
    pub fn contrast_v(&self)->Option<LeadCouponBand>{self.v.as_ref().map(show)}
    pub fn endpoint_cf(&self,end:usize)->Option<(bool,Vec<String>)>{Some(cf(self.v.as_ref()?.get(end)?))}
    pub fn attaining_reciprocal_gain_cf(&self,end:usize)->Option<(bool,Vec<String>)>{Some(cf(self.u.as_ref()?.get(end)?))}
    pub fn score(&self,band:[f64;2])->Result<Option<bool>,String>{
        if !valid(band){return Err("need a finite ordered terminal-contrast band".into());}
        Ok(self.v.as_ref().map(|v|overlaps(v,band)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spec()->EqualTotalSpec{
        EqualTotalSpec{reciprocal_gain:[0.5,2.],inverse_slope_v_per_a:[1.,2.],reference_domain_a:[-32.,32.],
            common_route_qualified:true,sharing_law_qualified:true,common_state_qualified:true,
            current_aperture_qualified:true,inverse_bounds_qualified:true}
    }
    fn pair(q:f64,c:[u32;2],v:[f64;2])->EqualTotalPair{
        EqualTotalPair{copies:c,achieved_total_a:[q;2],terminal_v:v.map(|x|[x,x])}
    }
    fn span(x:f64,y:f64)->LeadCouponBand{show(&[f(x),f(y)])}
    fn fit(p:&[EqualTotalPair])->EqualTotalFit{fit_equal_total_gain(&spec(),p).unwrap()}
    #[test]
    fn nested_secants_need_one_curve_and_return_attaining_raw_read_witnesses(){
        // Reference knots at u,1.5u,2u; the two half-interval drops are 0.5 V and 1 V.
        let a=pair(4.,[2,4],[11.5,10.]);let b=pair(6.,[3,4],[-3.,-4.]);
        let s=fit(&[a,b]);
        assert_eq!(s.status,EqualTotalStatus::Feasible);
        assert_eq!(s.independent_secant_u(),Some(span(1.,1.5)));
        assert_eq!(s.reciprocal_gain_support(),Some(span(1.,1.)));
        for end in 0..2 {
            for (j,p) in [a,b].iter().enumerate(){
                for side in 0..2 {
                    let w=s.read_witness(end,j,side).unwrap();
                    assert_eq!(w.reference_current_a,[Some(p.achieved_total_a[side]/f64::from(p.copies[side]));2]);
                    assert_eq!(w.terminal_v,p.terminal_v[side].map(Some));
                }
                assert_eq!(s.read_witness(end,j,0).unwrap().fixture_v,s.read_witness(end,j,1).unwrap().fixture_v);
            }
        }
        assert_eq!(s.read_witness(0,0,0).unwrap().local_v,s.read_witness(0,1,0).unwrap().local_v);
        let bad=fit(&[pair(4.,[2,4],[11.,10.]),b]);
        assert_eq!(bad.independent_secant_u(),Some(span(1.,1.)));
        assert_eq!(bad.status,EqualTotalStatus::Incompatible);
        assert!(bad.reciprocal_gain_support().is_none());
    }
    #[test]
    fn raw_bands_preserve_the_same_drop_when_a_total_repeats(){
        let a=pair(4.,[2,4],[11.5,10.]);
        let b=pair(4.,[2,4],[21.5,20.]); // same two contrasts but different absolute levels
        let s=fit(&[a,b]);
        assert!(s.independent_secant_u().is_some());
        assert_eq!(s.status,EqualTotalStatus::Incompatible);
        // A different total can have a different fixture even if coordinates coincide.
        let b=pair(8.,[4,8],[21.5,20.]);
        assert_eq!(fit(&[a,b]).status,EqualTotalStatus::Feasible);
    }
    #[test]
    fn held_difference_has_two_interior_gain_extrema_despite_identical_endpoint_predictions(){
        let mut sp=spec();sp.inverse_slope_v_per_a=[1.,3.];
        let s=fit_equal_total_gain(&sp,&[pair(4.,[2,4],[11.5,10.])]).unwrap();
        assert_eq!(s.reciprocal_gain_support(),Some(span(0.5,1.5)));
        // At either possible end-gain the entire segment is forced to an affine
        // limit, giving D/2=0.75. Neither end attains the true support bounds.
        let p=s.predict_contrast([3,4],[6.,6.],true).unwrap();
        assert_eq!(p.status,EqualTotalStatus::Feasible);
        assert_eq!(p.contrast_v(),Some(span(0.375,1.125)));
        assert_eq!(p.attaining_reciprocal_gain_cf(0),Some(cf(&f(0.75))));
        assert_eq!(p.attaining_reciprocal_gain_cf(1),Some(cf(&f(0.75))));
        assert_eq!(p.score([0.375,0.375]).unwrap(),Some(true));
        assert_eq!(p.score([1.125,1.125]).unwrap(),Some(true));
        assert_eq!(p.score([1.126,2.]).unwrap(),Some(false));
        assert_eq!(s.predict_contrast([4,3],[6.,6.],true).unwrap().contrast_v(),Some(span(-1.125,-0.375)));
        assert_eq!(s.predict_contrast([2,4],[4.,4.],true).unwrap().contrast_v(),Some(span(1.5,1.5)));
    }
    #[test]
    fn signed_reversed_pairs_and_non_dyadic_point_are_not_rounded_into_support(){
        let mut sp=spec();sp.reciprocal_gain=[0.25,1.];sp.inverse_slope_v_per_a=[3.,3.];
        let s=fit_equal_total_gain(&sp,&[pair(4.,[2,4],[9.,8.]),pair(-8.,[8,4],[-5.,-6.])]).unwrap();
        let third=Rat::from_i64(1).div(&Rat::from_i64(3));
        assert_eq!(s.endpoint_cf(0),Some(cf(&third)));
        assert_eq!(s.endpoint_cf(1),Some(cf(&third)));
        let [lo,hi]=third.bracket().map(Option::unwrap);
        assert!(lo<hi);
        assert_eq!(s.allows_reciprocal_gain([lo,lo]).unwrap(),Some(false));
        assert_eq!(s.allows_reciprocal_gain([hi,hi]).unwrap(),Some(false));
        assert_eq!(s.allows_reciprocal_gain([lo,hi]).unwrap(),Some(true));
        let p=s.predict_contrast([3,6],[-12.,-12.],true).unwrap();
        assert_eq!(p.contrast_v(),Some(span(-2.,-2.)));
    }
    #[test]
    fn identical_full_traces_can_have_a_different_gain_if_routes_are_not_matched(){
        // Real fixture has r+delta for the m-array and r for n. Take f(x)=x.
        // A wrong common fixture r' and alternative u' yield both *raw* traces
        // identically for every signed q, not just their difference. Separate
        // route-specific metal standards would distinguish these two toy paths.
        let (r,delta,u)=(0.25,1./64.,1.);
        let (alt_r,alt_u)=(7./32.,35./32.);
        let mut pairs=Vec::new();
        for q in [-6.,-3.,3.,6.] {
            let common=q*q*q/128.+q*q*q*q*q/4096.;
            let v=[common+q*(r+delta)+q*u/2.,common+q*r+q*u/3.];
            let vv=[common+q*alt_r+q*alt_u/2.,common+q*alt_r+q*alt_u/3.];
            assert_eq!(v,vv);
            assert_ne!(common+q*(r+delta),common+q*alt_r);
            assert_ne!(common+q*r,common+q*alt_r);
            pairs.push(pair(q,[2,3],v));
        }
        let mut sp=spec();sp.inverse_slope_v_per_a=[1.,1.];
        assert_eq!(fit_equal_total_gain(&sp,&pairs).unwrap().reciprocal_gain_support(),Some(span(alt_u,alt_u)));
        sp.common_route_qualified=false;
        assert_eq!(fit_equal_total_gain(&sp,&pairs).unwrap().status,EqualTotalStatus::Hold);
    }
    #[test]
    fn no_numeric_match_by_tolerance_no_nominal_data_no_pruning_of_unqualified_domain(){
        let p=pair(4.,[2,4],[11.5,10.]);let a=spec();
        for unqual in 0..5 {
            let mut sp=a;
            match unqual {0=>sp.common_route_qualified=false,1=>sp.sharing_law_qualified=false,
                2=>sp.common_state_qualified=false,3=>sp.current_aperture_qualified=false,_=>sp.inverse_bounds_qualified=false}
            let result=fit_equal_total_gain(&sp,&[p]).unwrap();
            assert_eq!(result.status,EqualTotalStatus::Hold);
            assert!(result.independent_secant_u().is_none());
        }
        let mut other=p;other.achieved_total_a[1]=f64::from_bits(4f64.to_bits()+1);
        assert_eq!(fit(&[other]).reason,"achieved_total_currents_differ");
        assert_eq!(fit(&[pair(0.,[2,4],[1.,2.])]).status,EqualTotalStatus::Hold);
        assert_eq!(fit(&[pair(-3.,[4,4],[1.,2.])]).status,EqualTotalStatus::Hold);
        let mut sp=a;sp.reference_domain_a=[0.,3.];
        assert_eq!(fit_equal_total_gain(&sp,&[p]).unwrap().reason,"inverse_domain_does_not_cover_prior");
        sp.reference_domain_a=[0.,4.];let s=fit_equal_total_gain(&sp,&[p]).unwrap();
        assert_eq!(s.predict_contrast([2,4],[32.,32.],true).unwrap().status,EqualTotalStatus::Hold);
        assert_eq!(s.predict_contrast([2,4],[4.,4.],false).unwrap().score([0.,100.]).unwrap(),None);
        assert!(s.predict_contrast([2,0],[4.,4.],true).is_err());
        assert!(s.allows_reciprocal_gain([0.,1.]).is_err());
        let mut invalid=p;invalid.terminal_v[0]=[2.,1.];assert!(fit_equal_total_gain(&a,&[invalid]).is_err());
        sp.inverse_slope_v_per_a=[0.,2.];assert!(fit_equal_total_gain(&sp,&[p]).is_err());
    }
    #[test]
    fn reference_singleton_has_unit_gain_and_order_crossings_do_not_become_exclusion(){
        // At q=4 the singleton coordinate is 4, the 2-array is 2u.
        // Their positive 1 V difference at unit inverse slope fixes u=1.5;
        // incorrectly scaling the single as well would give u=0.5.
        let mut sp=spec();sp.inverse_slope_v_per_a=[1.;2];
        let p=pair(4.,[1,2],[8.,7.]);
        let s=fit_equal_total_gain(&sp,&[p]).unwrap();
        assert_eq!(s.reciprocal_gain_support(),Some(span(1.5,1.5)));
        assert_eq!(s.read_witness(0,0,0).unwrap().reference_current_a,[Some(4.);2]);
        assert_eq!(s.read_witness(0,0,1).unwrap().reference_current_a,[Some(3.);2]);
        assert_eq!(s.predict_contrast([1,3],[-6.;2],true).unwrap().contrast_v(),Some(span(-3.,-3.)));
        // Order may reverse for u spanning 2; overlapping voltage boxes contain
        // zero and do not independently freeze the ordering.
        sp.reciprocal_gain=[1.,3.];
        let ambiguous=EqualTotalPair{terminal_v:[[0.,4.];2],..p};
        let a=fit_equal_total_gain(&sp,&[ambiguous]).unwrap();
        assert_eq!(a.reason,"reference_order_changes_inside_secant_support");
        assert_eq!(a.status,EqualTotalStatus::Hold);
        assert_eq!(a.independent_secant_u(),Some(span(1.,3.)));
        sp.reciprocal_gain=[1.,2.]; // topology tie at closed endpoint is feasible
        let a=fit_equal_total_gain(&sp,&[ambiguous]).unwrap();
        assert_eq!(a.reciprocal_gain_support(),Some(span(1.,2.)));
        assert_eq!(a.read_witness(1,0,0).unwrap().reference_current_a,a.read_witness(1,0,1).unwrap().reference_current_a);
        assert_eq!(a.read_witness(1,0,0).unwrap().local_v,a.read_witness(1,0,1).unwrap().local_v);
    }
    #[test]
    fn noisy_raw_apertures_and_independent_two_segment_primal_agree(){
        // Direct feasible primal: one full segment of length u, split exactly
        // halfway. Both half-drops lie in [.5su,.5tu]; their sum lies in [L,U].
        let mut cases=0;
        for s in [0.5,1.,2.] {
            for t in [2.,3.,4.] {
                for gain_prior in [[0.25,2.],[0.5,1.25],[1.,1.]] {
                    for (lo,hi) in [(0.25,1.25),(1.,1.),(1.,1.75),(2.,3.)] {
                        let mut sp=spec();sp.inverse_slope_v_per_a=[s,t];sp.reciprocal_gain=gain_prior;
                        // Measured raw bands have difference L..U.
                        let p=EqualTotalPair{copies:[2,4],achieved_total_a:[4.;2],
                            terminal_v:[[lo+3.,(lo+hi)/2.+3.],[(lo-hi)/2.+3.,3.]]};
                        let model=fit_equal_total_gain(&sp,&[p]).unwrap();
                        let (sl,st)=(f(s),f(t));let (lower,upper)=(f(lo),f(hi));
                        let l=f(gain_prior[0]).max(lower.div(&st));let h=f(gain_prior[1]).min(upper.div(&sl));
                        if l>h {assert_eq!(model.status,EqualTotalStatus::Incompatible);continue;}
                        let half=f(0.5);
                        let clip=|u:Rat|u.max(l.clone()).min(h.clone());
                        let xs=[l.clone(),h.clone(),clip(lower.div(&half.mul(&sl.add(&st)))),
                            clip(upper.div(&half.mul(&sl.add(&st))))];
                        let exp_l=xs.iter().map(|u|half.mul(u).mul(&sl).max(lower.sub(&half.mul(u).mul(&st)))).min().unwrap();
                        let exp_h=xs.iter().map(|u|half.mul(u).mul(&st).min(upper.sub(&half.mul(u).mul(&sl)))).max().unwrap();
                        let pred=model.predict_contrast([3,4],[6.;2],true).unwrap();
                        assert_eq!(pred.endpoint_cf(0),Some(cf(&exp_l)));
                        assert_eq!(pred.endpoint_cf(1),Some(cf(&exp_h)));cases+=1;
                    }
                }
            }
        }
        assert!(cases>75);
    }
}
