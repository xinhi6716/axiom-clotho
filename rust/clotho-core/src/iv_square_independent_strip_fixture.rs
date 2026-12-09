//! One preissued terminal-voltage query, an independently sensed local strip,
//! and a correlated passive cubic fixture trained only on one square size.
//!
//! On a local cell x in [a,b], every point L(x) <= I <= U(x) is assumed
//! attainable. The two affine edges may have either sign of slope. Critically,
//! admissibility of (x,I) must be independent of the calibrated (r,k). A strip
//! obtained by de-embedding the same source packet using those unknown r,k
//! cannot be crossed freely with their calibration polygon: that case is HOLD.
//!
//! At fixed I, H = r I + k I^3 is a linear functional on the entire closed
//! polygon P. It takes EVERY value between its vertex extrema, including when
//! P is a line or a point. For an independently allowed achieved terminal
//! band [V0,V1], hence, the possible x = V-H form [V0-max H,V1-min H].
//! Inverting the two affine strip edges gives affine lower and upper functions
//! of I for x, plus current-only constraints for horizontal edges. The two x
//! intervals intersect iff (i) the local constraints admit x, (ii) some
//! fixture vertex reaches all local lower bounds and (iii) a possibly DIFFERENT
//! vertex reaches below all local upper bounds. Each vertex comparison is
//! at most cubic. Exact closed-set intersection/union retains gaps and contacts.
//!
//! No held current enters issuance. This is sharp pointwise static support,
//! not a dynamical branch selector or joint prediction at several settings.
//! The code neither authenticates physical controls nor treats simulated
//! fixtures as measurement evidence.

use crate::iv_cubic_closed_support::{solve_closed, Component, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_folded_terminal::{FoldedKind, FoldedRelation, FoldedStatus};
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind, LeadCouponStatus};
use std::cmp::Ordering::{Equal, Greater, Less};

type Polynomial = [Rat; 4];
type Bracket = [Option<f64>; 2];
type Point = [Rat; 2];
fn z() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn f(v: f64) -> Rat { Rat::from_f64(v) }
fn minus(v: &Rat) -> Rat { z().sub(v) }
fn ordered(v: [f64; 2]) -> bool { v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] }

/// Lower/upper *current values at the two local-voltage endpoints*, not slopes.
/// A singleton local voltage is allowed with consistent endpoint values.
/// Gaps between listed closed cells are not filled.
#[derive(Clone, Copy, Debug)]
pub struct IndependentStripCell {
    pub local_v: [f64; 2],
    pub lower_a: [f64; 2],
    pub upper_a: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalStripBasis {
    /// Direct local-plane evidence or a separate proof of product support with
    /// the fixture. Not merely disjoint filenames or different estimators.
    IndependentlyQualified,
    /// Raw source voltages were de-embedded using this same uncertain fixture.
    DeembeddedUsingUncertainFixture,
    Unqualified,
}

#[derive(Clone, Debug)]
pub struct IndependentStripFixtureModel {
    pub cells: Vec<IndependentStripCell>,
    pub local_basis: LocalStripBasis,
    /// Every point between the two source edges at one x really is admitted;
    /// mere lower/upper outer bounds on an unknown curve are insufficient.
    pub strip_pointwise_attainable: bool,
    /// The union of the listed cells exhausts the query's possible local states.
    pub local_domain_attested: bool,
    /// Same fixed plane, regime, state and passive fixture; the achieved terminal
    /// band and local law can vary independently of the fixture calibration.
    pub common_setup_qualified: bool,
    pub qualified_current_a: [f64; 2],
    pub r_prior_ohm: [f64; 2],
    pub k_prior_v_per_a3: [f64; 2],
    /// Frozen calibration controls. Every row must be a previously qualified
    /// matched single/parallel control of the SAME printed training side.
    /// Do not supply a metal SHORT or second size, even as optional rows.
    pub training_side: f64,
    pub training_controls: Vec<LeadCoupon>,
}

#[derive(Clone, Debug)]
pub struct StripFixtureComponent {
    pub kind: FoldedKind,
    /// Two directed floating neighbors of each exact endpoint, separately.
    /// These are visualizations; never score a hard observation against them.
    pub lower_a: Bracket,
    pub upper_a: Bracket,
}

#[derive(Clone, Debug)]
struct Line { b: Rat, m: Rat }
impl Line {
    fn c(v: Rat) -> Self { Self { b:v, m:z() } }
    fn at(&self, i: &Rat) -> Rat { self.b.add(&self.m.mul(i)) }
    fn sub(&self, other: &Self) -> Self { Self { b:self.b.sub(&other.b), m:self.m.sub(&other.m) } }
    fn poly(&self) -> Polynomial { [self.b.clone(), self.m.clone(), z(), z()] }
}

#[derive(Clone, Debug)]
struct Fiber {
    lows: Vec<Line>, highs: Vec<Line>, scalar: Vec<Line>, range: [Rat;2],
}
impl Fiber {
    fn new(c: IndependentStripCell) -> Self {
        let [a,b]=c.local_v.map(f);
        let dx=b.sub(&a);
        let mut out=Self { lows:vec![Line::c(a.clone())],highs:vec![Line::c(b)],
            scalar:vec![],range:[f(c.lower_a[0].min(c.lower_a[1])),f(c.upper_a[0].max(c.upper_a[1]))] };
        for (lower, ends) in [(true,c.lower_a),(false,c.upper_a)] {
            let [left,right]=ends.map(f);
            let di=right.sub(&left);
            if di.sign()==Equal {
                // I-left >= 0, or left-I >= 0.
                out.scalar.push(if lower { Line { b:minus(&left),m:one() } }
                    else { Line { b:left,m:minus(&one()) } });
            } else {
                // x compared with a + (I-left)*dx/di, reversed for a negative slope.
                let m=dx.div(&di);
                let line=Line { b:a.sub(&left.mul(&m)),m };
                if (di.sign()==Less)==lower { out.lows.push(line); } else { out.highs.push(line); }
            }
        }
        out
    }

    fn domain(&self) -> Vec<Polynomial> {
        let mut rows:Vec<_>=self.scalar.iter().map(Line::poly).collect();
        for lo in &self.lows { for hi in &self.highs { rows.push(hi.sub(lo).poly()); } }
        rows
    }

    fn at(&self, i: &Rat) -> Option<[Rat;2]> {
        if i<&self.range[0] || i>&self.range[1] || self.scalar.iter().any(|p| p.at(i).sign()==Less) { return None; }
        let lo=self.lows.iter().map(|p| p.at(i)).max()?;
        let hi=self.highs.iter().map(|p| p.at(i)).min()?;
        (lo<=hi).then_some([lo,hi])
    }
}

// Exact closed intersection of already normalized supports. At a shared
// endpoint both cursors advance only after the possible singleton is emitted.
fn intersect(a:&[Component], b:&[Component]) -> Vec<Component> {
    let (mut i,mut j)=(0,0);
    let mut out=vec![];
    while i<a.len() && j<b.len() {
        let (p,q)=(&a[i],&b[j]);
        let lo=if p.lower.compare(&q.lower)==Less { &q.lower } else { &p.lower };
        let ord=p.upper.compare(&q.upper);
        let hi=if ord==Greater { &q.upper } else { &p.upper };
        if lo.compare(hi)!=Greater { out.push(Component { lower:lo.clone(),upper:hi.clone() }); }
        if ord!=Greater { i+=1; }
        if ord!=Less { j+=1; }
    }
    out
}

fn normalize(mut c:Vec<Component>) -> Vec<Component> {
    c.sort_by(|a,b| a.lower.compare(&b.lower));
    let mut out:Vec<Component>=vec![];
    for part in c {
        if let Some(t)=out.last_mut() {
            if part.lower.compare(&t.upper)!=Greater {
                if part.upper.compare(&t.upper)==Greater { t.upper=part.upper; }
                continue;
            }
        }
        out.push(part);
    }
    out
}

fn solve(fiber:&Fiber, v:&[Rat;2], vertices:&[Point]) -> Result<Vec<Component>,String> {
    let window=&fiber.range;
    let local=solve_closed(&fiber.domain(),window)?;
    if local.components().is_empty() { return Ok(vec![]); }
    let mut above=Vec::with_capacity(vertices.len());
    let mut below=Vec::with_capacity(vertices.len());
    for [r,k] in vertices {
        // V1 - H(vertex,I) >= each local lower. The other extremizer
        // may be different; requiring this vertex to satisfy both is WRONG.
        let rows:Vec<_>=fiber.lows.iter().map(|g|
            [v[1].sub(&g.b),minus(r).sub(&g.m),z(),minus(k)]).collect();
        above.push(solve_closed(&rows,window)?);
        let rows:Vec<_>=fiber.highs.iter().map(|h|
            [h.b.sub(&v[0]),h.m.add(r),z(),k.clone()]).collect();
        below.push(solve_closed(&rows,window)?);
    }
    let above=Support::union_all(above);
    let below=Support::union_all(below);
    Ok(intersect(&intersect(local.components(),above.components()),below.components()))
}

#[derive(Clone, Debug)]
struct Frozen {
    cells:Vec<Fiber>, vertices:Vec<Point>, terminal:[Rat;2],
}

/// A single exact feasible local state, terminal voltage and one common (r,k)
/// for a post-issue point query. The coefficient pair and the local coordinate
/// come from the SAME witness, not separate marginal solutions.
#[derive(Clone, Debug)]
pub struct StripFixtureWitness {
    pub cell_index:usize,
    /// Vertices of the frozen coupon polygon, in its canonical order; the
    /// witness is (1-weight)*first + weight*second. They may coincide.
    pub vertex_indices:[usize;2],
    pub second_vertex_weight:Bracket,
    pub local_v:Bracket,
    pub achieved_terminal_v:Bracket,
    pub r_ohm:Bracket,
    pub k_v_per_a3:Bracket,
    exact:[Rat;5],
}
impl StripFixtureWitness {
    /// Exact signed continued fractions (unsigned binary quotients):
    /// [local voltage, terminal voltage, r, k, second vertex weight].
    pub fn exact_cf(&self) -> [(bool,Vec<String>);5] {
        std::array::from_fn(|j| cf(&self.exact[j]))
    }
}

#[derive(Clone, Debug)]
pub struct IndependentStripFixtureForecast {
    pub status:FoldedStatus,
    pub reason:&'static str,
    pub components:Vec<StripFixtureComponent>,
    pub fixture_vertex_count:usize,
    parts:Vec<Component>,
    aperture:[f64;2],
    frozen:Option<Frozen>,
}
impl IndependentStripFixtureForecast {
    fn hold(aperture:[f64;2],reason:&'static str) -> Self {
        Self {status:FoldedStatus::Hold,reason,components:vec![],fixture_vertex_count:0,
            parts:vec![],aperture,frozen:None}
    }
    /// Closed observation versus the frozen exact support, including algebraic
    /// endpoints and singleton contacts. Outside the qualified aperture: HOLD.
    pub fn score_current(&self, observed_a:[f64;2]) -> Result<FoldedRelation,String> {
        if !ordered(observed_a) { return Err("finite ordered hard current band required".into()); }
        if self.frozen.is_none() || observed_a[0]<self.aperture[0] || observed_a[1]>self.aperture[1] {
            return Ok(FoldedRelation::NoPrediction);
        }
        let [lo,hi]=observed_a.map(f);
        let n=self.parts.partition_point(|p| p.upper.cmp_rat(&lo)==Less);
        Ok(if self.parts.get(n).is_some_and(|p| p.lower.cmp_rat(&hi)!=Greater) {
            FoldedRelation::IntersectsStaticSupport
        } else { FoldedRelation::Disjoint })
    }
    /// Recover an attained rational witness for an exact binary64 current.
    /// None if outside calibrated aperture, unsupported, or no forecast issued.
    pub fn witness_at(&self, current_a:f64) -> Result<Option<StripFixtureWitness>,String> {
        if !current_a.is_finite() {return Err("finite point current required".into());}
        let Some(s)=&self.frozen else {return Ok(None);};
        if current_a<self.aperture[0] || current_a>self.aperture[1] { return Ok(None); }
        let i=f(current_a);
        let i3=i.mul(&i).mul(&i);
        let drops:Vec<_>=s.vertices.iter().map(|[r,k]| r.mul(&i).add(&k.mul(&i3))).collect();
        let mut l=0;let mut h=0;
        for j in 1..drops.len() {
            if drops[j]<drops[l] {l=j;}
            if drops[j]>drops[h] {h=j;}
        }
        for (cell_index,c) in s.cells.iter().enumerate() {
            let Some([lo,hi])=c.at(&i) else {continue;};
            let x=lo.max(s.terminal[0].sub(&drops[h]));
            if x>hi.min(s.terminal[1].sub(&drops[l])) {continue;}
            let drop=drops[l].clone().max(s.terminal[0].sub(&x));
            let weight=if drops[l]==drops[h] {z()} else {drop.sub(&drops[l]).div(&drops[h].sub(&drops[l]))};
            let pair:Point=std::array::from_fn(|j| s.vertices[l][j].add(
                &weight.mul(&s.vertices[h][j].sub(&s.vertices[l][j]))));
            let achieved=x.add(&drop);
            return Ok(Some(StripFixtureWitness {cell_index,vertex_indices:[l,h],
                second_vertex_weight:weight.bracket(), local_v:x.bracket(),achieved_terminal_v:achieved.bracket(),
                r_ohm:pair[0].bracket(),k_v_per_a3:pair[1].bracket(),
                exact:[x,achieved,pair[0].clone(),pair[1].clone(),weight]}));
        }
        Ok(None)
    }
}

/// Forecast for one independently allowed achieved terminal band; [V,V] is
/// the fixed-voltage case. Does not accept any held current. Empty calibrated
/// current support is distinct from an unqualified/inconsistent calibration.
pub fn predict_independent_strip_terminal_current(
    model:&IndependentStripFixtureModel, terminal_v:[f64;2],
) -> Result<IndependentStripFixtureForecast,String> {
    use FoldedStatus::*;
    if !ordered(terminal_v) || !ordered(model.qualified_current_a) || !model.training_side.is_finite()
        || model.training_side<=0. || !ordered(model.r_prior_ohm) || model.r_prior_ohm[0]<0.
        || !ordered(model.k_prior_v_per_a3) || model.k_prior_v_per_a3[0]<0. {
        return Err("ordered finite terminal/aperture bands, positive training side and nonnegative fixture priors required".into());
    }
    for c in &model.cells {
        if !ordered(c.local_v) || !c.lower_a.iter().chain(&c.upper_a).all(|e|e.is_finite())
            || (0..2).any(|j| c.lower_a[j]>c.upper_a[j])
            || (c.local_v[0]==c.local_v[1] && (c.lower_a[0]!=c.lower_a[1] || c.upper_a[0]!=c.upper_a[1])) {
            return Err("finite ordered local voltage and noncrossing affine endpoints required".into());
        }
    }
    let hold=|s| Ok(IndependentStripFixtureForecast::hold(model.qualified_current_a,s));
    match model.local_basis {
        LocalStripBasis::DeembeddedUsingUncertainFixture=>return hold("local_strip_depends_on_same_uncertain_fixture"),
        LocalStripBasis::Unqualified=>return hold("local_strip_independence_not_qualified"),
        LocalStripBasis::IndependentlyQualified=>(),
    }
    if !model.common_setup_qualified {return hold("common_state_plane_fixture_or_terminal_independence_unqualified");}
    if !model.strip_pointwise_attainable {return hold("local_strip_is_only_an_outer_enclosure");}
    if !model.local_domain_attested {return hold("local_state_domain_not_attested");}
    if model.cells.is_empty() || model.cells.len()>256 {return hold("no_cells_or_closed_cell_budget_exceeded");}
    if model.training_controls.is_empty() {return hold("no_same_size_fixture_calibration");}
    for c in &model.training_controls {
        match c.kind {
            LeadCouponKind::MetalShort=>return hold("metal_short_reserved_for_external_validation"),
            LeadCouponKind::Parallel{side,..} if side!=model.training_side=>return hold("other_square_size_reserved_for_external_validation"),
            _=>(),
        }
    }
    if model.cells.iter().any(|c| (0..2).any(|j| c.lower_a[j]<model.qualified_current_a[0] || c.upper_a[j]>model.qualified_current_a[1])) {
        return hold("local_strip_leaves_qualified_fixture_current_aperture");
    }
    let fit=fit_lead_coupon(model.r_prior_ohm,model.k_prior_v_per_a3,&model.training_controls,true)?;
    match fit.status {
        LeadCouponStatus::Unqualified=>return hold("unqualified_fixture_training_control"),
        LeadCouponStatus::Incompatible=>return hold("same_size_fixture_training_controls_incompatible"),
        LeadCouponStatus::Feasible=>(),
    }
    let vertices=fit.exact_vertices();
    if vertices.is_empty() || vertices.len().saturating_mul(model.cells.len())>2048 {
        return hold("empty_fixture_or_exact_cell_vertex_budget_exceeded");
    }
    let cells:Vec<_>=model.cells.iter().copied().map(Fiber::new).collect();
    let v=terminal_v.map(f);
    let mut parts=vec![];
    for c in &cells {parts.extend(solve(c,&v,vertices)?);}
    let parts=normalize(parts);
    let components=parts.iter().map(|p| StripFixtureComponent {
        kind:if p.is_point() {FoldedKind::Point} else {FoldedKind::Interval},
        lower_a:p.lower.bracket(),upper_a:p.upper.bracket() }).collect();
    let (status,reason)=if parts.is_empty(){(NoStaticSolution,"no_static_solution_in_attested_product_model")}
        else {(StaticSupport,"sharp_continuous_fixture_independent_local_strip")};
    Ok(IndependentStripFixtureForecast {status,reason,components,fixture_vertex_count:vertices.len(),
        parts,aperture:model.qualified_current_a,
        frozen:Some(Frozen {cells,vertices:vertices.to_vec(),terminal:v})})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(a:i64,b:i64)->Rat {Rat::from_i64(a).div(&Rat::from_i64(b))}
    fn control(side:f64, amps:f64, drop:[f64;2]) -> LeadCoupon {
        LeadCoupon { id:"train-one-side-only".into(),kind:LeadCouponKind::Parallel{copies:2,side},
            current_a:[amps;2], voltage_v:drop,qualified:true }
    }
    fn primary() -> IndependentStripFixtureModel {
        // Delta(V) = (3/8)*r + 7*(3/8)^3*k = 237/1024, hence
        // r + (63/64) k = 79/128. Neither SHORT nor second size is needed.
        IndependentStripFixtureModel {
            cells:vec![IndependentStripCell{local_v:[1.,3.],lower_a:[2.,0.],upper_a:[2.,0.]}],
            local_basis:LocalStripBasis::IndependentlyQualified,strip_pointwise_attainable:true,
            local_domain_attested:true,common_setup_qualified:true,qualified_current_a:[-4.,4.],
            r_prior_ohm:[0.,1.],k_prior_v_per_a3:[3./8.,5./8.],training_side:1.,
            training_controls:vec![control(1.,3./8.,[237./1024.;2])] }
    }
    fn issue(m:&IndependentStripFixtureModel, v:[f64;2]) -> IndependentStripFixtureForecast {
        predict_independent_strip_terminal_current(m,v).unwrap()
    }
    fn hit(p:&IndependentStripFixtureForecast, current:[f64;2]) -> bool {
        p.score_current(current).unwrap()==FoldedRelation::IntersectsStaticSupport
    }

    #[test]
    fn folded_fixture_interior_admits_two_predictions_neither_vertex_can_make() {
        let m=primary();
        let v=[21./8.;2];
        let p=issue(&m,v);
        assert_eq!((p.status,p.fixture_vertex_count,p.components.len()),(FoldedStatus::StaticSupport,2,2));
        assert!(p.components.iter().all(|c| c.kind==FoldedKind::Interval));
        for c in [0.5,1.] {
            assert!(hit(&p,[c;2]));
            let w=p.witness_at(c).unwrap().unwrap();
            assert_eq!(w.exact[0],f(3.-c));assert_eq!(w.exact[1],f(v[0]));
            assert_eq!(w.exact[2],q(1,8));assert_eq!(w.exact[3],q(1,2));
            assert_eq!(w.exact[4],q(1,2));assert_ne!(w.vertex_indices[0],w.vertex_indices[1]);
            assert_eq!(w.exact_cf()[4],cf(&q(1,2)));
        }
        assert_eq!(p.score_current([0.75;2]).unwrap(),FoldedRelation::Disjoint);
        assert!(p.witness_at(0.75).unwrap().is_none());
        let mut m1=m.clone();m1.r_prior_ohm=[127./512.;2];m1.k_prior_v_per_a3=[3./8.;2];
        let mut m2=m.clone();m2.r_prior_ohm=[1./512.;2];m2.k_prior_v_per_a3=[5./8.;2];
        let (a,b)=(issue(&m1,v),issue(&m2,v));
        let (mut joint,mut vertex_only,mut hull)=(0,0,0);
        for j in 0..=1024 {
            let x=j as f64/512.;
            joint+=usize::from(hit(&p,[x;2]));
            vertex_only+=usize::from(hit(&a,[x;2])||hit(&b,[x;2]));
            hull+=usize::from(p.parts[0].lower.cmp_rat(&f(x))!=Greater && p.parts[1].upper.cmp_rat(&f(x))!=Less);
        }
        assert_eq!((joint,vertex_only,hull),(102,0,298));
        // An independent coefficient rectangle admits a current the true
        // correlated calibration excludes. The broad control is a comparator.
        let mut marginal=m.clone();marginal.r_prior_ohm=[1./512.,127./512.];
        marginal.training_controls[0].voltage_v=[0.,1.];
        let box_forecast=issue(&marginal,v);
        assert_eq!(box_forecast.fixture_vertex_count,4);
        assert!(hit(&box_forecast,[0.75;2]));
        let uncertain=issue(&m,[v[0]-1./128.,v[1]+1./128.]);
        assert!(!hit(&uncertain,[23./32.,25./32.]));
        assert!(hit(&uncertain,[0.5;2]));
    }

    #[test]
    fn rational_calibration_vertex_transfers_without_using_float_displays() {
        let mut m=primary();
        m.cells=vec![IndependentStripCell{local_v:[0.;2],lower_a:[0.5;2],upper_a:[1.;2]}];
        m.r_prior_ohm=[0.;2];m.k_prior_v_per_a3=[0.,1.];
        // Training (1/2)*r + (7/8)*k = 1/2 gives k=4/7 exactly.
        m.training_controls=vec![control(1.,0.5,[0.5;2])];
        let p=issue(&m,[49./128.;2]);
        assert_eq!((p.fixture_vertex_count,p.components.len(),p.components[0].kind),(1,1,FoldedKind::Point));
        assert!(hit(&p,[7./8.;2]));
        let next=f64::from_bits((7f64/8.).to_bits()+1);
        assert!(!hit(&p,[next;2]));
        let w=p.witness_at(7./8.).unwrap().unwrap();
        assert_eq!(w.k_v_per_a3,q(4,7).bracket());
        assert_ne!(w.k_v_per_a3[0],w.k_v_per_a3[1]);
        assert_eq!(w.exact_cf()[3],cf(&q(4,7)));
        assert_eq!(w.vertex_indices,[0,0]);
    }

    #[test]
    fn contact_flat_cells_and_gaps_are_closed_and_do_not_merge_through_missing_local_states() {
        let mut m=primary();
        m.r_prior_ohm=[0.;2];m.k_prior_v_per_a3=[1.;2];
        m.training_controls=vec![control(1.,0.5,[7./8.;2])];
        // V(I)=2-3I+I^3; V=0 touches I=1 with no sign change.
        m.cells=vec![IndependentStripCell{local_v:[-4.,2.],lower_a:[2.,0.],upper_a:[2.,0.]}];
        let tangent=issue(&m,[0.;2]);
        assert_eq!(tangent.components.len(),1);
        assert_eq!(tangent.components[0].kind,FoldedKind::Point);
        assert!(hit(&tangent,[1.;2]));assert!(!hit(&tangent,[0.,0.99]));
        m.k_prior_v_per_a3=[0.;2];m.training_controls[0].voltage_v=[0.;2];
        let a=IndependentStripCell{local_v:[0.;2],lower_a:[-1.;2],upper_a:[-0.5;2]};
        let b=IndependentStripCell{local_v:[1.;2],lower_a:[0.5;2],upper_a:[1.;2]};
        m.cells=vec![b,a,b]; // unsorted and duplicate
        let pieces=issue(&m,[0.,1.]);
        assert_eq!(pieces.components.len(),2);
        assert!(hit(&pieces,[-0.5;2]));assert!(!hit(&pieces,[-0.49,0.49]));
        let w=pieces.witness_at(0.75).unwrap().unwrap();assert_eq!(w.exact[0],f(1.));
        assert_eq!(w.exact[1],f(1.));assert_eq!(w.cell_index,0);
        assert_eq!(issue(&m,[0.5;2]).status,FoldedStatus::NoStaticSolution);
        assert_eq!(pieces.score_current([-10.,0.5]).unwrap(),FoldedRelation::NoPrediction);
    }

    #[test]
    fn evidence_and_training_roles_hold_instead_of_leaking_or_reporting_an_exclusion() {
        let mut m=primary();
        let v=[21./8.;2];
        m.local_basis=LocalStripBasis::DeembeddedUsingUncertainFixture;
        let p=issue(&m,v);
        assert_eq!(p.reason,"local_strip_depends_on_same_uncertain_fixture");
        assert_eq!(p.score_current([0.75;2]).unwrap(),FoldedRelation::NoPrediction);
        assert!(p.witness_at(0.5).unwrap().is_none());
        m.local_basis=LocalStripBasis::Unqualified;assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.strip_pointwise_attainable=false;assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.common_setup_qualified=false;assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.local_domain_attested=false;assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.qualified_current_a=[0.,1.];assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.training_controls.clear();assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.training_controls[0].qualified=false;assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.training_controls[0].voltage_v=[30.,40.];assert_eq!(issue(&m,v).status,FoldedStatus::Hold);
        m=primary();m.training_controls[0].kind=LeadCouponKind::MetalShort;
        assert_eq!(issue(&m,v).reason,"metal_short_reserved_for_external_validation");
        m=primary();m.training_controls[0].kind=LeadCouponKind::Parallel{copies:2,side:2.};
        assert_eq!(issue(&m,v).reason,"other_square_size_reserved_for_external_validation");
        m=primary();m.cells[0].upper_a[0]=-100.;
        assert!(predict_independent_strip_terminal_current(&m,v).is_err());
        assert!(predict_independent_strip_terminal_current(&primary(),[2.,1.]).is_err());
        assert!(issue(&primary(),v).score_current([f64::NAN,1.]).is_err());
    }

    // Independent oracle: clip the physically attainable x interval to the
    // local cell first. Project that clipped strip onto I using endpoint
    // currents (continuous filled trapezoid), never invert a local edge, find
    // a polynomial root, or ask the production code for its polygon vertices.
    fn oracle(c:&IndependentStripCell,i:&Rat,v:&[Rat;2])->bool {
        let i3=i.mul(i).mul(i);
        // Training is 0 <= r/2+7k/8 <= 1/2 on [0,1]^2.
        let h=[z(),i.clone(),q(4,7).mul(&i3)];
        let a=f(c.local_v[0]);let b=f(c.local_v[1]);
        let x=a.clone().max(v[0].sub(h.iter().max().unwrap()));
        let y=b.clone().min(v[1].sub(h.iter().min().unwrap()));
        if x>y {return false;}
        let at=|t:&Rat,p:[f64;2]| if a==b {f(p[0])} else {
            f(p[0]).mul(&b.sub(t)).add(&f(p[1]).mul(&t.sub(&a))).div(&b.sub(&a))
        };
        &at(&x,c.lower_a).min(at(&y,c.lower_a))<=i && i<=&at(&x,c.upper_a).max(at(&y,c.upper_a))
    }

    #[test]
    fn independent_horizontal_trapezoid_oracle_signed_currents_slopes_and_terminal_widths() {
        let mut m=primary();m.r_prior_ohm=[0.,1.];m.k_prior_v_per_a3=[0.,1.];
        m.training_controls=vec![control(1.,0.5,[0.,0.5])];
        let mut total=0;let mut positive=0;
        for s in 0..30 {
            let lo=[((s*5)%13) as f64/4.-1.5,((s*3+2)%13) as f64/4.-1.5];
            let up=[lo[0]+(s%4) as f64/4.,lo[1]+((s+1)%5) as f64/4.];
            let a=(s%5) as f64/4.-1.;
            m.cells=vec![IndependentStripCell{local_v:[a,a+1.25],lower_a:lo,upper_a:up},
                IndependentStripCell{local_v:[-1.5,0.5],lower_a:[-1.5,0.5],upper_a:[-1.25,0.5]}];
            let v=(s%9) as f64/4.-1.;let terminal=[v,v+(s%3) as f64/8.];
            let p=issue(&m,terminal);assert_eq!(p.fixture_vertex_count,3);
            for j in -40..=40 {
                let x=j as f64/16.;let rr=f(x);
                let want=m.cells.iter().any(|c|oracle(c,&rr,&terminal.map(f)));
                assert_eq!(hit(&p,[x;2]),want,"strip {s} at {x}");
                let w=p.witness_at(x).unwrap();
                assert_eq!(w.is_some(),want);
                if let Some(w)=w {
                    let [lx,vt,r,k,t]=w.exact;
                    assert!(r>=z() && k>=z() && r.add(&q(7,4).mul(&k))<=one());
                    assert!(t>=z() && t<=one());
                    let c=m.cells[w.cell_index];
                    assert!(lx>=f(c.local_v[0]) && lx<=f(c.local_v[1]));
                    let frac=lx.sub(&f(c.local_v[0])).div(&f(c.local_v[1]).sub(&f(c.local_v[0])));
                    let val=|e:[f64;2]|f(e[0]).add(&frac.mul(&f(e[1]).sub(&f(e[0]))));
                    assert!(val(c.lower_a)<=rr && rr<=val(c.upper_a));
                    assert!(vt>=f(terminal[0]) && vt<=f(terminal[1]));
                    assert_eq!(lx.add(&r.mul(&rr)).add(&k.mul(&rr).mul(&rr).mul(&rr)),vt);
                    positive+=1;
                }
                total+=1;
            }
        }
        assert_eq!(total,2430);assert!(positive>300 && positive<2000,"{positive}");
    }
}
