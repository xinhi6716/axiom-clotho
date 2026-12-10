//! Two independently registered SHORT reads governed by the *same* unknown
//! mixing fraction. Fixed reference and mixed voltages must be exact points.
//! Registers the raw operators before either held read; retains the single-read
//! design's active-line, physical-window, metal and second-size constraints.
//!
//! After the references fix the clock coefficients as functions of kappa, the
//! two observations say F_i(k) = p B_i(k), with affine F_i,B_i. Their cross
//! product is at most quadratic. A zero cross product alone is insufficient:
//! *each* row must have an attainable p in the registered interval, including
//! rows with B_i=0. With both marginal tests AND the zero cross product this
//! is sufficient: a nonzero direction fixes p, or both rows allow all p.
//! Thus an identity determinant can give intervals; otherwise we keep only
//! attained algebraic roots. All components are closed. These are conditional
//! model realizations, not hardware calibration, statistical or transfer claims.
use super::{
    cap, cf, clock_row, f, in_span, issue_mixture, n, union, valid_band, valid_id, zero, Aff,
    Bracket, ClockAtom, Conditional, Exact, FirstPair, MixtureDesign, MixturePlan, MixturePlanStatus,
    MixtureQualification, MixtureStatus, Rat, RawBand, Row, SecondBands, Span,
};
use crate::iv_forest_quadratic::{Quad, QuadField};
use std::cmp::Ordering;

/// The second mixed read: A,B are normalized separately, just as for the first.
#[derive(Clone, Debug)]
pub struct AdditionalWindow {
    pub id: String,
    pub operators: [Vec<ClockAtom>; 2],
}

#[derive(Clone, Debug)]
pub struct SharedMixturePlan {
    first: MixturePlan,
    extra_id: String,
    extra_ops: [Row; 2],
}

/// Freeze both candidate pairs and a single common p BEFORE reading any SHORT
/// or second-size voltage. 'same_fraction_prequalified' is a physical
/// assumption about the two operators, not a consequence of equal means or IDs.
pub fn issue_shared(
    design: &MixtureDesign,
    extra: &AdditionalWindow,
    qual: MixtureQualification,
    same_fraction_prequalified: bool,
    first: &FirstPair,
) -> Result<SharedMixturePlan, String> {
    if !valid_id(&extra.id)
        || [&design.first.id, &design.second.id, &design.mixed_id]
            .into_iter()
            .chain(design.references.iter().map(|w| &w.id))
            .any(|id| id == &extra.id)
    {
        return Err("distinct registered second mixed SHORT ID required".into());
    }
    let mut one = issue_mixture(design, qual, first)?;
    let mut cols = vec![0, 1];
    if design.clock.quadratic_time { cols.push(2); }
    cols.push(3);
    if design.clock.time_current_interaction { cols.push(5); }
    cols.push(4);
    let ops = [
        clock_row(&extra.id, &extra.operators[0], &cols)?,
        clock_row(&extra.id, &extra.operators[1], &cols)?,
    ];
    if one.frozen.is_some() {
        let wind = design.fixture_current_window_a.map(f);
        if !same_fraction_prequalified {
            one.status = MixturePlanStatus::Unqualified;
            one.frozen = None;
        } else if !extra.operators.iter().flatten().all(|a| in_span(&f(a.current_a), &wind)) {
            one.status = MixturePlanStatus::OutsideFixtureCurrentWindow;
            one.frozen = None;
        }
    }
    Ok(SharedMixturePlan { first: one, extra_id: extra.id.clone(), extra_ops: ops })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedStatus {
    Compatible,
    Incompatible,
    PlanNotIssued,
    AcquisitionUnqualified,
    /// Reference and mixed SHORT observations must be points. The second-size
    /// active singleton/array, when supplied, can still have hard raw bands.
    NonPointShortOutsideScope,
}

/// Portable exact description. For an irrational number the monic polynomial
/// x² + linear*x + constant is irreducible over Q, and 'upper' selects its root.
/// Every rational field is a signed continued fraction, not a float.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactAlgebraic {
    Rational(Exact),
    Quadratic { linear: Exact, constant: Exact, upper: bool },
}

/// Exact real algebraic value. Its field conjugate travels with it so a caller
/// can export the exact value of p, k, D, and every raw, not just an enclosure.
#[derive(Clone, Debug)]
pub struct AlgebraicValue { x: Quad, conjugate: Quad }
impl PartialEq for AlgebraicValue {
    fn eq(&self, rhs: &Self) -> bool { self.x == rhs.x }
}
impl Eq for AlgebraicValue {}
impl PartialOrd for AlgebraicValue {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> { Some(self.cmp(rhs)) }
}
impl Ord for AlgebraicValue {
    fn cmp(&self, rhs: &Self) -> Ordering { self.x.cmp(&rhs.x) }
}
impl AlgebraicValue {
    fn embedding(q: Rat) -> Self {
        let x = QuadField::new(n(0)).expect("rational field").rational(q);
        Self { conjugate: x.clone(), x }
    }
    fn conjugate_pair(x: Quad, conjugate: Quad) -> Self { Self { x, conjugate } }
    fn add(&self, b: &Self) -> Self {
        Self::conjugate_pair(self.x.add(&b.x), self.conjugate.add(&b.conjugate))
    }
    fn sub(&self, b: &Self) -> Self {
        Self::conjugate_pair(self.x.sub(&b.x), self.conjugate.sub(&b.conjugate))
    }
    fn mul(&self, b: &Self) -> Self {
        Self::conjugate_pair(self.x.mul(&b.x), self.conjugate.mul(&b.conjugate))
    }
    fn div(&self, b: &Self) -> Self {
        Self::conjugate_pair(self.x.div(&b.x), self.conjugate.div(&b.conjugate))
    }
    fn from_line(line: &Aff, k: &Self) -> Self {
        Self::embedding(line.a.clone()).add(&k.mul(&Self::embedding(line.b.clone())))
    }
    pub fn exact(&self) -> ExactAlgebraic {
        if let Some(q) = self.x.as_rational() {
            return ExactAlgebraic::Rational(cf(q));
        }
        let trace = self.x.add(&self.conjugate);
        let norm = self.x.mul(&self.conjugate);
        ExactAlgebraic::Quadratic {
            linear: cf(&n(0).sub(trace.as_rational().expect("rational trace"))),
            constant: cf(norm.as_rational().expect("rational norm")),
            upper: self.x > self.conjugate,
        }
    }
    /// Directed readout only. Neither bracket endpoint equals an irrational.
    pub fn bracket(&self) -> Bracket { self.x.bracket() }
    pub fn cmp_f64(&self, y: f64) -> Result<Ordering, String> {
        if !y.is_finite() { return Err("finite comparison required".into()); }
        Ok(self.x.cmp(&self.x.rational_like(f(y))))
    }
}

type Piece = [AlgebraicValue; 2];

fn row_law(row: &Row, coeff: &[Aff]) -> Aff {
    debug_assert_eq!(row.len(), coeff.len());
    Aff {
        a: row.iter().zip(coeff).fold(n(0), |s, (w,t)| s.add(&w.mul(&t.a))),
        b: row.iter().zip(coeff).fold(n(0), |s, (w,t)| s.add(&w.mul(&t.b))),
    }
}
#[derive(Clone, Debug)]
struct Equation { residual: Aff, direction: Aff }
fn equation(laws: &[Aff; 2], y: &Rat) -> Equation {
    Equation {
        residual: Aff { a: y.sub(&laws[0].a), b: n(0).sub(&laws[0].b) },
        direction: laws[1].sub(&laws[0]),
    }
}
fn product(a: &Aff, b: &Aff) -> [Rat; 3] {
    [a.a.mul(&b.a), a.a.mul(&b.b).add(&a.b.mul(&b.a)), a.b.mul(&b.b)]
}
fn determinant(eq: &[Equation; 2]) -> [Rat; 3] {
    let ab = product(&eq[0].residual, &eq[1].direction);
    let ba = product(&eq[1].residual, &eq[0].direction);
    std::array::from_fn(|i| ab[i].sub(&ba[i]))
}
/// None distinguishes an identity from a polynomial having no real roots.
fn roots([c,b,a]: &[Rat; 3]) -> Option<Vec<AlgebraicValue>> {
    if zero(a) {
        if zero(b) { return if zero(c) { None } else { Some(vec![]) }; }
        return Some(vec![AlgebraicValue::embedding(n(0).sub(c).div(b))]);
    }
    let d = b.mul(b).sub(&n(4).mul(a).mul(c));
    if d < n(0) { return Some(vec![]); }
    let den = n(2).mul(a);
    let center = n(0).sub(b).div(&den);
    if zero(&d) { return Some(vec![AlgebraicValue::embedding(center)]); }
    let field = QuadField::new(d).expect("nonnegative discriminant");
    let dscale = n(1).div(&den);
    let u = field.element(center.clone(), dscale.clone());
    let v = field.element(center, n(0).sub(&dscale));
    // Square discriminants collapse to rationals inside QuadField. Their
    // algebraic conjugate is themselves, not the other rational root.
    let make = |x: Quad, other: Quad| {
        let conjugate = if x.as_rational().is_some() { x.clone() } else { other };
        AlgebraicValue::conjugate_pair(x, conjugate)
    };
    let mut out = vec![make(u.clone(),v.clone()), make(v,u)];
    out.sort();
    Some(out)
}

fn rational_piece(s: &Span) -> Piece {
    std::array::from_fn(|j| AlgebraicValue::embedding(s[j].clone()))
}
fn within(k: &AlgebraicValue, s: &Piece) -> bool { k >= &s[0] && k <= &s[1] }

/// Intersect an already bounded rational support with the *necessary* second
/// marginal. Only the determinant later enforces the common-fraction coupling.
fn clip_extra(prior: &[Span], laws: &[Aff;2], y: &Rat, p: &Span) -> Vec<Span> {
    let l = laws[0].mix(&laws[1], &p[0]);
    let h = laws[0].mix(&laws[1], &p[1]);
    let neg_y = n(0).sub(y);
    let mut out = Vec::new();
    for s in prior {
        for (lo,hi) in [(&l,&h),(&h,&l)] {
            let mut cut = s.clone();
            if cap(&mut cut,lo,y) && cap(&mut cut,&hi.neg(),&neg_y) { out.push(cut); }
        }
    }
    union(out)
}

fn coupled_support(marginal: &[Span], poly: &[Rat; 3]) -> Vec<Piece> {
    let bounds: Vec<_> = marginal.iter().map(rational_piece).collect();
    match roots(poly) {
        None => bounds,
        Some(ks) => ks.into_iter().filter(|k| bounds.iter().any(|s| within(k,s)))
            .map(|k| [k.clone(),k]).collect(),
    }
}
fn common_fraction(eq: &[Equation;2], p: &Span, k: &AlgebraicValue) -> Option<Piece> {
    let zero = AlgebraicValue::embedding(n(0));
    let bounds = rational_piece(p);
    let mut chosen = None;
    for row in eq {
        let f = AlgebraicValue::from_line(&row.residual,k);
        let b = AlgebraicValue::from_line(&row.direction,k);
        if b == zero {
            if f != zero { return None; }
        } else {
            let value = f.div(&b);
            if !within(&value,&bounds) || chosen.as_ref().is_some_and(|old| old != &value) {
                return None;
            }
            chosen = Some(value);
        }
    }
    Some(chosen.map_or(bounds, |p| [p.clone(),p]))
}

#[derive(Clone, Debug)]
struct Joint {
    first: Conditional,
    extra_laws: [Aff;2],
    signals: [Rat;2],
    eq: [Equation;2],
    polynomial: [Rat;3],
    support: Vec<Piece>,
}
#[derive(Clone, Debug)]
pub struct SharedProfile {
    pub status: SharedStatus,
    joint: Option<Joint>,
}

impl SharedMixturePlan {
    pub fn status(&self) -> MixturePlanStatus { self.first.status }
    pub fn first_only_k_cf(&self) -> Option<[Exact;2]> { self.first.first_only_k_cf() }
    pub fn first_only_contrast_cf(&self) -> Option<[Exact;2]> { self.first.first_only_contrast_cf() }

    /// Both registered mixed reads may be supplied in either order. The flag
    /// reattests the issue conditions, including one actual p across both.
    pub fn profile(
        &self, refs: &[RawBand], mixed: [&RawBand; 2], second: Option<&SecondBands>,
        still_qualified: bool,
    ) -> Result<SharedProfile,String> {
        let [m1,m2] = if mixed[0].id == self.first.mixed_id && mixed[1].id == self.extra_id {
            mixed
        } else if mixed[1].id == self.first.mixed_id && mixed[0].id == self.extra_id {
            [mixed[1],mixed[0]]
        } else { return Err("exactly one of each issued mixed SHORT ID required".into()); };
        if !valid_band(m2.volts) { return Err("finite ordered second mixed SHORT band required".into()); }
        let prior = self.first.profile(refs,m1,second,still_qualified)?;
        let hold = |status| Ok(SharedProfile { status, joint: None });
        let Some(cond) = prior.data else {
            return hold(match prior.status {
                MixtureStatus::PlanNotIssued => SharedStatus::PlanNotIssued,
                MixtureStatus::AcquisitionUnqualified => SharedStatus::AcquisitionUnqualified,
                MixtureStatus::NonPointReferenceOutsideScope => SharedStatus::NonPointShortOutsideScope,
                _ => unreachable!("scored single row carries its support, even if empty"),
            });
        };
        if m1.volts[0] != m1.volts[1] || m2.volts[0] != m2.volts[1] {
            return hold(SharedStatus::NonPointShortOutsideScope);
        }
        let signals = [f(m1.volts[0]),f(m2.volts[0])];
        let laws = std::array::from_fn(|j| row_law(&self.extra_ops[j],&cond.coeff));
        let eq = [equation(&cond.law,&signals[0]),equation(&laws,&signals[1])];
        let polynomial = determinant(&eq);
        let marginal = clip_extra(&cond.support,&laws,&signals[1],&cond.f.p);
        let support = coupled_support(&marginal,&polynomial);
        let status = if support.is_empty() { SharedStatus::Incompatible } else { SharedStatus::Compatible };
        Ok(SharedProfile { status, joint: Some(Joint {
            first: cond, extra_laws: laws, signals, eq, polynomial, support,
        }) })
    }
}

/// One full clock/fixture witness. Arrays use issue order, NOT input order.
/// If both rows are blind at k, fraction_range is the entire allowed p range;
/// fraction_b chooses its lower end to reconstruct both raw observations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedWitness {
    pub kappa: AlgebraicValue,
    pub fixture_r: AlgebraicValue,
    pub fraction_b: AlgebraicValue,
    pub fraction_range: [AlgebraicValue;2],
    pub clock_coefficients: Vec<AlgebraicValue>,
    pub fixed_short_volts: Vec<AlgebraicValue>,
    pub endpoint_operator_volts: [[AlgebraicValue;2];2],
    pub mixed_short_volts: [AlgebraicValue;2],
    pub first_pair_v: [AlgebraicValue;2],
    pub first_local_mean_v: AlgebraicValue,
    pub second_contrast_v: AlgebraicValue,
    pub second_pair_v: [AlgebraicValue;2],
    pub second_local_mean_v: AlgebraicValue,
}

impl Joint {
    fn witness(&self,k: &AlgebraicValue) -> Option<SharedWitness> {
        if !self.support.iter().any(|s| within(k,s)) { return None; }
        let c = &self.first;
        let z = &c.f;
        let fraction_range = common_fraction(&self.eq,&z.p,k)?;
        let p = &fraction_range[0];
        let eval = |v: &Aff| AlgebraicValue::from_line(v,k);
        let theta = c.coeff.iter().map(eval).collect();
        let refs = z.clock_rows.iter().map(|r| eval(&row_law(r,&c.coeff))).collect();
        let ends: [[AlgebraicValue;2];2] = [&c.law,&self.extra_laws].map(|law| std::array::from_fn(|j| eval(&law[j])));
        let raw: [AlgebraicValue;2] = std::array::from_fn(|i| ends[i][0].add(&p.mul(&ends[i][1].sub(&ends[i][0]))));
        debug_assert!(raw.iter().zip(&self.signals).all(|(v,y)| v.x == v.x.rational_like(y.clone())));
        let value = eval(&z.d);
        let one = if let Some([a,b]) = &c.second {
            AlgebraicValue::embedding(a[0].clone()).max(AlgebraicValue::embedding(b[0].clone()).sub(&value))
        } else { eval(&z.second_single) };
        let first_pair_v = rational_piece(&z.first_v);
        let first_local_mean_v = first_pair_v[0].sub(&eval(&z.first_single));
        Some(SharedWitness {
            kappa: k.clone(), fixture_r: eval(&z.r), fraction_b: p.clone(), fraction_range,
            clock_coefficients: theta, fixed_short_volts: refs, endpoint_operator_volts: ends,
            mixed_short_volts: raw, first_pair_v, first_local_mean_v,
            second_contrast_v: value.clone(), second_pair_v: [one.clone(),one.add(&value)],
            second_local_mean_v: one.sub(&eval(&z.second_single)),
        })
    }
}

impl SharedProfile {
    /// None means not scored. Some([]) means no one common k,p realization.
    /// Every piece is attained at BOTH ends; duplicates are never discretized.
    pub fn k_components(&self) -> Option<Vec<[AlgebraicValue;2]>> {
        Some(self.joint.as_ref()?.support.clone())
    }
    pub fn contrast_components(&self) -> Option<Vec<[AlgebraicValue;2]>> {
        let j = self.joint.as_ref()?;
        let mut ds: Vec<Piece> = j.support.iter().map(|s| {
            let d = &j.first.f.d;
            let mut v = std::array::from_fn(|i| AlgebraicValue::from_line(d,&s[i]));
            if v[1] < v[0] { v.swap(0,1); }
            v
        }).collect();
        ds.sort_by(|a,b| a[0].cmp(&b[0]));
        // A nonzero affine map is injective on k; the only collapsed pieces
        // come from a constant contrast. Those coincide exactly.
        ds.dedup();
        Some(ds)
    }
    /// Polynomial c + b*k + a*k², in increasing-power order. Zero polynomial
    /// means the equations are dependent, NOT that every k or p is feasible.
    pub fn determinant_cf(&self) -> Option<[Exact;3]> {
        let j = self.joint.as_ref()?;
        Some(std::array::from_fn(|i| cf(&j.polynomial[i])))
    }
    pub fn witness_at(&self,k: &AlgebraicValue) -> Option<SharedWitness> {
        self.joint.as_ref()?.witness(k)
    }
    pub fn k_witness(&self,k: f64) -> Result<Option<SharedWitness>,String> {
        if !k.is_finite() { return Err("finite cubic candidate required".into()); }
        Ok(self.witness_at(&AlgebraicValue::embedding(f(k))))
    }
    pub fn endpoint_witnesses(&self) -> Option<Vec<[SharedWitness;2]>> {
        let j = self.joint.as_ref()?;
        Some(j.support.iter().map(|s| std::array::from_fn(|i| j.witness(&s[i]).expect("attained component endpoint"))).collect())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{ApertureAtom, ClockModel, ReferenceWindow, SizeLaw};
    use std::cmp::Ordering::{Greater,Less};

    fn q(a:i64,b:i64)->Rat { n(a).div(&n(b)) }
    fn r(a:i64,b:i64)->AlgebraicValue { AlgebraicValue::embedding(q(a,b)) }
    fn atom(t:f64,i:f64,w:u32)->ClockAtom { ClockAtom{time:t,current_a:i,weight:w} }
    fn size(id:&str,side:f64,j:f64)->SizeLaw {
        SizeLaw{id:id.into(),side,copies:2,per_cell:vec![ApertureAtom{current_a:j,ticks:1}]}
    }
    fn qual()->MixtureQualification {
        MixtureQualification{achieved_sharing_and_matched_within_pair_laws:true,
            independent_stable_active_contrasts:true,common_fixture_and_current_window:true,
            single_aperture_family_and_fraction_prequalified:true}
    }
    fn point(id:&str,v:f64)->RawBand { RawBand{id:id.into(),volts:[v;2]} }
    fn setup()->(MixtureDesign,AdditionalWindow,FirstPair,Vec<RawBand>,[RawBand;2]) {
        let coords=[(0.,-1.),(1.,-0.5),(3.,-1.),(4.,1.)];
        let refv=[31./16.,145./64.,-1357./128.,-233./16.];
        let ws=coords.iter().enumerate().map(|(j,&(t,i))|ReferenceWindow{id:format!("r{}",j),atoms:vec![atom(t,i,1)]}).collect();
        let refs=refv.iter().enumerate().map(|(j,&x)|point(&format!("r{}",j),x)).collect();
        let d=MixtureDesign{first:size("small",1.,1.),second:size("large",2.,0.5),references:ws,mixed_id:"m1".into(),
            operators:[vec![atom(2.,0.5,1)],vec![atom(15./8.,1./8.,4),atom(5./2.,2.,1)]],fraction:[0.,1.],
            fixture_current_window_a:[-2.,2.],prior_k:None,require_nonnegative_metal_linear:true,
            clock:ClockModel{quadratic_time:true,time_current_interaction:false,common_route_qualified:true,
                measured_apertures_qualified:true,nuisance_law_qualified:true,metal_nonlinearity_corrected:true}};
        let e=AdditionalWindow{id:"m2".into(),operators:[vec![atom(7./4.,0.5,1),atom(9./4.,1.5,1)],vec![atom(2.,1.,1)]]};
        (d,e,FirstPair{id:"small".into(),volts:[0.,7./8.]},refs,[point("m1",143./128.),point("m2",21./8.)])
    }

    // Direct uncompressed clock law, independent of the fitted moment matrix.
    fn physical_raw(t:&[AlgebraicValue],atoms:&[ClockAtom])->AlgebraicValue {
        let mut v=r(0,1); let mut mass=0;
        for a in atoms {
            let time=AlgebraicValue::embedding(f(a.time));
            let i=AlgebraicValue::embedding(f(a.current_a));
            let y=t[0].add(&t[1].mul(&time)).add(&t[2].mul(&time).mul(&time))
                .add(&t[3].mul(&i)).add(&t[4].mul(&i).mul(&i).mul(&i));
            v=v.add(&y.mul(&r(i64::from(a.weight),1))); mass+=i64::from(a.weight);
        }
        v.div(&r(mass,1))
    }
    fn physical_theta(k:&AlgebraicValue)->Vec<AlgebraicValue> {
        let delta=k.sub(&r(1,16));
        [r(5,1),r(1,4),r(-189,128),r(3,1),r(1,16)].iter()
            .zip([r(-1,4),r(-3,8),r(1,8),r(-5,4),r(1,1)])
            .map(|(base,slope)|base.add(&slope.mul(&delta))).collect()
    }
    fn cert(y:&AlgebraicValue, lin:Rat, con:Rat, upper:bool) {
        assert_eq!(y.exact(), ExactAlgebraic::Quadratic { linear:cf(&lin),constant:cf(&con),upper });
    }
    #[test]
    fn matched_mean_two_isolated_irrationals_have_portable_exact_full_witnesses() {
        let (d,e,first,mut refs,m)=setup();
        let plan=issue_shared(&d,&e,qual(),true,&first).unwrap();
        assert_eq!(plan.status(),MixturePlanStatus::Issued);
        refs.reverse();
        let z=plan.profile(&refs,[&m[1],&m[0]],None,true).unwrap();
        assert_eq!(z.status,SharedStatus::Compatible);
        let ks=z.k_components().unwrap(); let ds=z.contrast_components().unwrap();
        let ws=z.endpoint_witnesses().unwrap();
        assert_eq!(ks.len(),2); assert_eq!(ds.len(),2);
        for (j,ends) in ws.iter().enumerate() {
            let w=&ends[0];
            assert_eq!(w, &ends[1]); assert_eq!(ks[j][0],ks[j][1]);
            assert_eq!(w.fraction_range,[w.fraction_b.clone(),w.fraction_b.clone()]);
            let k=&w.kappa;
            cert(k,q(-110968,782464),q(3135,782464),j==1);
            cert(&w.fraction_b,q(-10259,8835),q(624,2945),j==1);
            cert(&w.second_contrast_v,q(-393365,782464),q(2811571,50077696),j==0);
            assert_eq!(ds[1-j],[w.second_contrast_v.clone(),w.second_contrast_v.clone()]);
            for y in [k,&w.fraction_b,&w.second_contrast_v] {
                let [lo,hi]=y.bracket().map(Option::unwrap);
                assert_eq!(hi.to_bits(),lo.to_bits()+1);
                assert_eq!(y.cmp_f64(lo),Ok(Greater)); assert_eq!(y.cmp_f64(hi),Ok(Less));
            }
            for near in k.bracket().map(Option::unwrap) { assert!(z.k_witness(near).unwrap().is_none()); }
            let t=physical_theta(k); assert_eq!(w.clock_coefficients,t);
            for (a,raw) in d.references.iter().zip(&w.fixed_short_volts) {
                assert_eq!(&physical_raw(&t,&a.atoms),raw);
                let yy=refs.iter().find(|obs| obs.id==a.id).unwrap().volts[0];
                assert_eq!(raw.exact(),ExactAlgebraic::Rational(cf(&f(yy))));
            }
            for (i,ops) in [&d.operators,&e.operators].iter().enumerate() {
                let a=physical_raw(&t,&ops[0]); let b=physical_raw(&t,&ops[1]);
                let y=a.add(&w.fraction_b.mul(&b.sub(&a)));
                assert_eq!(w.endpoint_operator_volts[i],[a,b]);
                assert_eq!(w.mixed_short_volts[i],y);
                assert_eq!(y.exact(),ExactAlgebraic::Rational(cf(&f(m[i].volts[0]))));
            }
            assert_eq!(w.fixture_r,r(7,8).sub(&r(7,1).mul(k)));
            let single_law=w.fixture_r.add(k);
            assert_eq!(w.first_pair_v,[w.first_local_mean_v.add(&single_law),
                w.first_local_mean_v.add(&r(2,1).mul(&w.fixture_r)).add(&r(8,1).mul(k))]);
            let v0=w.second_local_mean_v.add(&r(1,2).mul(&w.fixture_r)).add(&r(1,8).mul(k));
            let v1=w.second_local_mean_v.add(&w.fixture_r).add(k);
            assert_eq!(w.second_pair_v,[v0.clone(),v1.clone()]);
            assert_eq!(w.second_contrast_v,v1.sub(&v0));
        }
        // Independent equations at k=0 accept different mixing fractions.
        let mut second_as_single=d.clone();
        second_as_single.mixed_id=e.id.clone(); second_as_single.operators=e.operators.clone();
        let p1=issue_mixture(&d,qual(),&first).unwrap().profile(&refs,&m[0],None,true).unwrap().k_witness(0.).unwrap().unwrap().fraction_b;
        let p2=issue_mixture(&second_as_single,qual(),&first).unwrap().profile(&refs,&m[1],None,true).unwrap().k_witness(0.).unwrap().unwrap().fraction_b;
        assert_ne!(p1,p2); assert!(z.k_witness(0.).unwrap().is_none());
    }

    #[test]
    fn fraction_window_and_signed_active_raw_pair_select_opposite_roots() {
        let (mut d,e,first,refs,m)=setup();
        let run=|d:&MixtureDesign,s:Option<&SecondBands>| {
            issue_shared(d,&e,qual(),true,&first).unwrap().profile(&refs,[&m[0],&m[1]],s,true).unwrap()
        };
        let roots=run(&d,None).k_components().unwrap();
        d.fraction=[0.,0.5]; assert_eq!(run(&d,None).k_components().unwrap(),vec![roots[0].clone()]);
        d.fraction=[0.5,1.]; assert_eq!(run(&d,None).k_components().unwrap(),vec![roots[1].clone()]);
        let s=SecondBands{id:"large".into(),volts:[[-1.;2],[-1.,-0.75]]};
        let yes=run(&d,Some(&s)); assert_eq!(yes.k_components().unwrap(),vec![roots[1].clone()]);
        let w=yes.endpoint_witnesses().unwrap(); let pair=&w[0][0].second_pair_v;
        assert_eq!(pair[0],r(-1,1)); assert!(pair[1]>=r(-1,1)&&pair[1]<=r(-3,4));
        d.fraction=[0.,0.5]; let no=run(&d,Some(&s));
        assert_eq!(no.status,SharedStatus::Incompatible); assert_eq!(no.k_components(),Some(vec![]));
        d.fraction=[0.,1.]; d.second.per_cell=d.first.per_cell.clone();
        let constant=run(&d,None);
        assert_eq!(constant.k_components().unwrap(),roots);
        assert_eq!(constant.contrast_components(),Some(vec![[r(7,8),r(7,8)]]));
    }

    #[test]
    fn coincident_rows_identity_keeps_two_closed_intervals_and_joint_blind_point() {
        let (mut d,mut e,first,refs,mut m)=setup();
        e.operators=d.operators.clone(); m[1].volts=m[0].volts;
        let run=|d:&MixtureDesign,e:&AdditionalWindow,m:&[RawBand;2]| {
            issue_shared(d,e,qual(),true,&first).unwrap().profile(&refs,[&m[0],&m[1]],None,true).unwrap()
        };
        let z=run(&d,&e,&m);
        assert_eq!(z.determinant_cf(),Some([cf(&n(0)),cf(&n(0)),cf(&n(0))]));
        assert_eq!(z.k_components(),Some(vec![[r(0,1),r(3,64)],[r(47,496),r(1,8)]]));
        assert_eq!(z.k_witness(0.).unwrap().unwrap().fraction_b,r(48,95));
        assert!(z.k_witness(1./16.).unwrap().is_none());
        // Both rows are independent of p at this k, and both match.
        d.fraction=[0.25,0.75]; m[0].volts=[141./128.;2]; m[1].volts=m[0].volts;
        let blind=run(&d,&e,&m).k_witness(1./16.).unwrap().unwrap();
        assert_eq!(blind.fraction_range,[r(1,4),r(3,4)]); assert_eq!(blind.fraction_b,r(1,4));
        // At the algebraic cross-product root the direction is zero, but the
        // two raw targets disagree. Do not divide by zero or admit the pole.
        m[1].volts=[143./128.;2]; assert_eq!(run(&d,&e,&m).status,SharedStatus::Incompatible);
    }

    fn line(a:i64,b:i64)->Aff { Aff{a:n(a),b:n(b)} }
    fn eq(f:Aff,b:Aff)->Equation { Equation{residual:f,direction:b} }
    fn generic(eqs:&[Equation;2],ks:Span,ps:Span)->Vec<Piece> {
        let mut spans=vec![ks];
        for eq in eqs {
            let a=eq.residual.neg(); let b=Aff{a:a.a.add(&eq.direction.a),b:a.b.add(&eq.direction.b)};
            spans=clip_extra(&spans,&[a,b],&n(0),&ps);
        }
        coupled_support(&spans,&determinant(eqs))
    }
    #[test]
    fn cross_product_constant_linear_repeated_square_imaginary_and_zero_directions() {
        // Residuals F_i and directions B_i, not two independently chosen p_i.
        let cases:Vec<([Equation;2],Vec<Piece>)>=vec![
            ([eq(line(0,0),line(0,0)),eq(line(0,0),line(0,0))],vec![[r(0,1),r(1,1)]]),
            ([eq(line(1,0),line(0,0)),eq(line(1,0),line(1,0))],vec![]),
            ([eq(line(0,1),line(0,1)),eq(line(1,-1),line(1,0))],vec![[r(0,1),r(0,1)]]),
            ([eq(line(1,0),line(1,0)),eq(line(0,0),line(1,0))],vec![]),
            ([eq(line(0,1),line(1,0)),eq(line(1,-1),line(1,0))],vec![[r(1,2),r(1,2)]]),
            ([eq(line(0,1),line(1,0)),eq(line(-1,0),line(0,1))],vec![]),
            // p=k. k(16k-16)=-3 gives rational k=1/4 or 3/4.
            ([eq(line(0,1),line(1,0)),eq(line(-3,0),line(-16,16))],vec![[r(1,4),r(1,4)],[r(3,4),r(3,4)]]),
            ([eq(line(0,1),line(1,0)),eq(line(0,2),line(2,0))],vec![[r(0,1),r(1,1)]]),
        ];
        for (eqs,answer) in cases {
            let ps=[n(0),n(1)];
            let got=generic(&eqs,[n(0),n(1)],ps.clone()); assert_eq!(got,answer);
            for s in got { for k in s { assert!(common_fraction(&eqs,&ps,&k).is_some()); } }
        }
    }

    #[test]
    fn exact_rational_grid_oracle_uses_direct_raw_equations_without_elimination() {
        let mut seed=4481u64;
        let mut draw=|| {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed>>32) as i64 % 5 - 2
        };
        let mut probes=0; let mut yes=0; let mut no=0;
        for j in 0..144 {
            let a=eq(line(draw(),draw()),line(draw(),draw()));
            let mut b=eq(line(draw(),draw()),line(draw(),draw()));
            if j%6==0 { b=a.clone(); }
            if j%6==1 { b=eq(line(0,0),line(0,0)); }
            let eqs=[a,b];
            let bounds=if j%4==0 {[q(1,2),q(1,2)]} else {[q(1,4),q(3,4)]};
            let cs=generic(&eqs,[n(-1),n(1)],bounds.clone());
            for l in -16..=16 {
                let k=q(l,16); let qk=AlgebraicValue::embedding(k.clone());
                let want=eqs.iter().find_map(|e| {
                    let b=e.direction.at(&k);
                    if zero(&b) { None } else { Some(e.residual.at(&k).div(&b)) }
                }).unwrap_or_else(|| bounds[0].clone());
                let attainable=in_span(&want,&bounds) && eqs.iter().all(|e| e.residual.at(&k)==want.mul(&e.direction.at(&k)));
                assert_eq!(cs.iter().any(|s| within(&qk,s)),attainable,"design {j} probe {l}");
                let range=common_fraction(&eqs,&bounds,&qk);
                assert_eq!(range.is_some(),attainable);
                if let Some(p)=range {
                    assert_eq!(p[0],AlgebraicValue::embedding(want)); yes+=1;
                } else { no+=1; }
                probes+=1;
            }
        }
        assert_eq!(probes,4752); assert!(yes>40&&no>4000);
    }

    #[test]
    fn flags_ref_order_and_atom_level_generating_packet_for_all_four_clock_models() {
        let (mut d,mut e,mut first,_,_)=setup();
        d.operators=[vec![atom(0.,0.,1)],vec![atom(2.,2.,1)]];
        e.operators=[vec![atom(1.,-2.,1),atom(3.,1.,1)],vec![atom(1.,1.,1)]];
        first.volts=[-0.25,-0.25+1.+7./16.];
        for quadratic_time in [false,true] { for interaction in [false,true] {
            d.clock.quadratic_time=quadratic_time; d.clock.time_current_interaction=interaction;
            let mut coords=vec![(0.,0.),(1.,0.),(0.,1.)];
            if quadratic_time { coords.push((2.,0.)); } if interaction { coords.push((1.,1.)); }
            d.references=coords.iter().enumerate().map(|(i,&(t,c))|ReferenceWindow{id:format!("a{i}"),atoms:vec![atom(t,c,1)]}).collect();
            let law=|t:f64,i:f64| 0.25-0.5*t + if quadratic_time {0.125*t*t} else {0.} +
                2.*i + i*i*i/16. + if interaction {-0.25*t*i} else {0.};
            let mut refs:Vec<_>=d.references.iter().map(|w|point(&w.id,law(w.atoms[0].time,w.atoms[0].current_a))).collect();
            let read=|op:&[ClockAtom]| op.iter().map(|a|f64::from(a.weight)*law(a.time,a.current_a)).sum::<f64>()/
                op.iter().map(|a|f64::from(a.weight)).sum::<f64>();
            let mix=|s:&[Vec<ClockAtom>;2]| (3.*read(&s[0])+read(&s[1]))/4.;
            let m=[point("m1",mix(&d.operators)),point("m2",mix(&e.operators))];
            refs.reverse();
            let j=issue_shared(&d,&e,qual(),true,&first).unwrap().profile(&refs,[&m[1],&m[0]],None,true).unwrap();
            let w=j.k_witness(1./16.).unwrap().unwrap();
            let mut theta=vec![r(1,4),r(-1,2)];
            if quadratic_time {theta.push(r(1,8));} theta.push(r(2,1));
            if interaction {theta.push(r(-1,4));} theta.push(r(1,16));
            assert_eq!(w.clock_coefficients,theta); assert_eq!(w.fraction_b,r(1,4));
            assert_eq!(w.fixture_r,r(1,1));
            assert_eq!(w.mixed_short_volts,m.map(|b|AlgebraicValue::embedding(f(b.volts[0]))));
        }}
    }

    #[test]
    fn malformed_and_unqualified_packets_are_not_incompatibility() {
        let (d,mut e,first,mut refs,mut m)=setup();
        let run=|e:&AdditionalWindow,p|issue_shared(&d,e,qual(),p,&first);
        let held=run(&e,false).unwrap();
        assert_eq!(held.status(),MixturePlanStatus::Unqualified);
        assert_eq!(held.profile(&refs,[&m[0],&m[1]],None,true).unwrap().status,SharedStatus::PlanNotIssued);
        let mut invalid=e.clone(); invalid.operators[0][0].weight=0;
        assert!(run(&invalid,true).is_err());
        invalid=e.clone();invalid.operators[1][0].current_a=3.;
        assert_eq!(run(&invalid,true).unwrap().status(),MixturePlanStatus::OutsideFixtureCurrentWindow);
        for id in ["", "m1","small","large","r1","trailing "] {let mut z=e.clone();z.id=id.into();assert!(run(&z,true).is_err());}
        let plan=run(&e,true).unwrap(); let old=plan.first_only_k_cf();
        assert_eq!(old,Some([cf(&n(0)),cf(&q(1,8))]));
        e.operators[0].clear(); // plan froze the operator, not a borrowed slice
        assert!(plan.profile(&refs,[&m[0],&m[0]],None,true).is_err());
        let dropout=plan.profile(&refs,[&m[0],&m[1]],None,false).unwrap();
        assert_eq!(dropout.status,SharedStatus::AcquisitionUnqualified);assert_eq!(dropout.k_components(),None);
        m[1].volts[1]+=0.25;
        let wide=plan.profile(&refs,[&m[0],&m[1]],None,true).unwrap();
        assert_eq!(wide.status,SharedStatus::NonPointShortOutsideScope);assert_eq!(wide.k_components(),None);
        m[1].volts[1]=m[1].volts[0];refs[0].volts[1]+=0.25;
        assert_eq!(plan.profile(&refs,[&m[0],&m[1]],None,true).unwrap().status,SharedStatus::NonPointShortOutsideScope);
        refs[0].id=refs[1].id.clone(); assert!(plan.profile(&refs,[&m[0],&m[1]],None,true).is_err());
        assert_eq!(plan.first_only_k_cf(),old);
        assert!(r(1,3).cmp_f64(f64::NAN).is_err());
    }
}
