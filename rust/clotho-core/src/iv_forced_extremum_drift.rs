//! Predict the next current without ordering nonmonotone reads by current.
//!
//! On one independently registered edge let `g <= Y'(x) <= h` almost
//! everywhere, with an absolutely continuous branch and exact endpoint
//! currents. After optional sign reflection, `g < 0 < h`. The upper envelope
//! is the smaller of the forward line of slope h and the backward line of
//! slope g. If an attained prefix current forces their intersection value,
//! its coordinate must be the intersection, and the *whole* branch is the
//! two lines: each saturated integral of a nonnegative derivative deficit
//! is zero. This is an inference from a sharp extremal observation, not an
//! assumed tent shape for arbitrary nonmonotone data.
//!
//! Every raw indication obeys `x_i = v_i + a + b*(t_i - t_anchor)` on the
//! same plane. Each flank has at most two inverse spatial bands. For a chosen
//! inverse band L..U and raw indication l..u, the necessary AND sufficient
//! strip is `L-u <= a + b*dt_i <= U-l`. For each branch combination these
//! strips form a compact polygon (including a point or segment): the anchor
//! bounds a, and a different-time flank bounds b. Evaluate the fourth affine
//! correction at all feasible vertices; add its independently guaranteed
//! indication band, then map this interval through the forced branch. Merge
//! touching closed images only. If even one compatible extrapolation leaves
//! the registered edge, abstain; do not silently clip risks to the edge.
//!
//! Applies to instantaneous point readings with this additive meter model,
//! not unknown current-dependent lead drops or changing hysteretic states.
//! Unlike the monotone three-size transfer in `iv_square_shared_drift`, this
//! does not infer the held edge from other sizes or borrow their calibration.
//! The supplied endpoint/slope information must apply to this branch; no
//! hardware, aperture law or metrological certification is supplied here.

use crate::iv_forest_rational::Rat;

pub type EndpointDisplay = [Option<f64>; 2];
type Band = [Rat; 2];
type Point = [Rat; 2];

fn q(x: f64) -> Rat { Rat::from_f64(x) }
fn pair(x: Rat, y: Rat) -> Band { if x <= y { [x, y] } else { [y, x] } }
fn valid(x: [f64; 2]) -> bool { x[0].is_finite() && x[1].is_finite() && x[0] <= x[1] }
fn meet(a: &Band, b: &Band) -> Option<Band> {
    let l = a[0].clone().max(b[0].clone());
    let h = a[1].clone().min(b[1].clone());
    (l <= h).then_some([l, h])
}
fn union(mut parts: Vec<Band>) -> Vec<Band> {
    parts.sort();
    let mut result: Vec<Band> = Vec::new();
    for s in parts {
        if let Some(last) = result.last_mut() {
            if s[0] <= last[1] {
                if s[1] > last[1] { last[1] = s[1].clone(); }
                continue;
            }
        }
        result.push(s);
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extremum { Maximum, Minimum }

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    /// Increasing registered coordinates with corresponding endpoint currents.
    pub registered_v: [f64; 2],
    pub endpoint_a: [f64; 2],
    pub derivative_a_per_v: [f64; 2],
    /// Preregister which physical current extremum the anchor could force.
    pub extremum: Extremum,
}

#[derive(Clone, Copy, Debug)]
pub struct Read {
    pub time: f64,
    pub indicated_v: [f64; 2],
    pub current_a: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Query {
    /// Acquired in strictly increasing time order on an equivalent branch.
    pub prefix: [Read; 3],
    pub anchor_index: usize,
    pub issue_time: f64,
    pub held_time: f64,
    /// Frozen hard box for what the meter will actually indicate, not a
    /// programmed target that might not be reached. No future current input.
    pub held_indicated_v: [f64; 2],
    /// Optional independent hard bounds. Offset basis is the anchor time.
    pub offset_at_anchor_v: Option<[f64; 2]>,
    pub drift_v_per_time: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub struct Qualifications {
    pub registered_edge_and_slope_bounds: bool,
    pub equivalent_state_and_prefix_on_edge: bool,
    pub common_pointwise_affine_meter_and_clock: bool,
    /// Hard *jointly* attainable Cartesian boxes for otherwise unrestricted
    /// indications, raw errors and optional drift priors (not marginal CIs).
    pub independent_hard_boxes_and_held_aperture: bool,
}

#[derive(Clone, Debug)]
pub enum Forecast {
    Sharp(SharpSupport),
    Hold(&'static str),
    /// The endpoints violate the derivative assumption.
    SourceIncompatible,
    /// The anchor exceeds the sharp extremum or no single meter fits all
    /// acquired raw bands. This does not diagnose a physical failure.
    PrefixIncompatible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandRelation { Disjoint, Intersects, Contained }

/// Internally exact; displayed nonrepresentable endpoints bracket the same
/// rational with adjacent binary64 values. None means a display overflow.
#[derive(Clone, Debug)]
pub struct SharpSupport {
    parts: Vec<Band>,
    roof: Roof,
    branches: Vec<Branch>,
    dt: [Rat; 4],
    indicated: [Band; 4],
}

#[derive(Clone, Debug)]
pub struct Witness {
    pub offset_at_anchor_v: EndpointDisplay,
    pub drift_v_per_time: EndpointDisplay,
    /// Three prefix values followed by one delayed value.
    pub attained_indicated_v: [EndpointDisplay; 4],
    pub registered_v: [EndpointDisplay; 4],
    pub currents_a: [EndpointDisplay; 4],
}

impl SharpSupport {
    /// Each [lower,upper] is itself a pair of exact-endpoint display brackets.
    pub fn components(&self) -> Vec<[EndpointDisplay; 2]> {
        self.parts.iter().map(|x| [x[0].bracket(), x[1].bracket()]).collect()
    }

    pub fn relation(&self, observed_a: [f64; 2]) -> Result<BandRelation, String> {
        if !valid(observed_a) { return Err("finite ordered held-current band required".into()); }
        let b = observed_a.map(q);
        Ok(if self.parts.iter().any(|s| s[0] <= b[0] && b[1] <= s[1]) { BandRelation::Contained }
        else if self.parts.iter().any(|s| meet(s, &b).is_some()) { BandRelation::Intersects }
        else { BandRelation::Disjoint })
    }

    /// Construct ONE shared raw meter, all prefix coordinates/indications
    /// and an attained fourth indication for an exact binary64 held current.
    /// This delayed witness is never used to issue the support.
    pub fn witness_for_current(&self, held_a: f64) -> Result<Option<Witness>, String> {
        if !held_a.is_finite() { return Err("finite delayed current required".into()); }
        let y = q(held_a).mul(&self.roof.sign);
        for x4 in self.roof.inverse(&[y.clone(), y]) {
            for b in &self.branches {
                let mut strips = b.strips.clone();
                strips.push(Strip::from_raw(&self.dt[3], &x4, &self.indicated[3]));
                if let Some(p) = vertices(&strips).into_iter().next() {
                    let u: [Rat; 4] = std::array::from_fn(|j| corr(&p, &self.dt[j]));
                    let xs: [Rat; 4] = std::array::from_fn(|j| {
                        let range = if j < 3 { &b.spatial[j] } else { &x4 };
                        range[0].clone().max(self.indicated[j][0].add(&u[j]))
                    });
                    return Ok(Some(Witness {
                        offset_at_anchor_v: p[0].bracket(), drift_v_per_time: p[1].bracket(),
                        attained_indicated_v: std::array::from_fn(|j| xs[j].sub(&u[j]).bracket()),
                        registered_v: std::array::from_fn(|j| xs[j].bracket()),
                        currents_a: std::array::from_fn(|j| self.roof.at(&xs[j]).mul(&self.roof.sign).bracket()),
                    }));
                }
            }
        }
        Ok(None)
    }
}

#[derive(Clone, Debug)]
struct Roof {
    edge: Band, x: Rat, y: Rat, g: Rat, h: Rat, sign: Rat,
}
impl Roof {
    fn at(&self, x: &Rat) -> Rat {
        self.y.add(&x.sub(&self.x).mul(if x < &self.x { &self.h } else { &self.g }))
    }
    fn inverse(&self, y: &Band) -> Vec<Band> {
        let mut pieces = Vec::new();
        for (s, arm) in [
            (&self.h, [self.edge[0].clone(), self.x.clone()]),
            (&self.g, [self.x.clone(), self.edge[1].clone()]),
        ] {
            let x = |v: &Rat| self.x.add(&v.sub(&self.y).div(s));
            if let Some(a) = meet(&pair(x(&y[0]), x(&y[1])), &arm) { pieces.push(a); }
        }
        union(pieces)
    }
    fn image(&self, x: &Band) -> Band {
        let [low, mut high] = pair(self.at(&x[0]), self.at(&x[1]));
        if x[0] <= self.x && self.x <= x[1] { high = self.y.clone(); }
        pair(low.mul(&self.sign), high.mul(&self.sign))
    }
}

// A true strip lo <= linear[0]*offset + linear[1]*drift <= hi.
#[derive(Clone, Debug)]
struct Strip { linear: Point, limits: Band }
impl Strip {
    fn from_raw(dt: &Rat, spatial: &Band, raw: &Band) -> Self {
        Self { linear: [q(1.), dt.clone()], limits: [spatial[0].sub(&raw[1]), spatial[1].sub(&raw[0])] }
    }
}
#[derive(Clone, Debug)]
struct Branch { spatial: [Band; 3], strips: Vec<Strip> }

fn corr(p: &Point, dt: &Rat) -> Rat { p[0].add(&p[1].mul(dt)) }

fn vertices(s: &[Strip]) -> Vec<Point> {
    let mut kept = Vec::new();
    for (i, u) in s.iter().enumerate() {
        for v in &s[i+1..] {
            let [a,b] = &u.linear;
            let [c,d] = &v.linear;
            let det = a.mul(d).sub(&b.mul(c));
            if det == q(0.) { continue; }
            for e in &u.limits {
                for f in &v.limits {
                    let p = [e.mul(d).sub(&b.mul(f)).div(&det), a.mul(f).sub(&e.mul(c)).div(&det)];
                    if !kept.contains(&p) && s.iter().all(|t| {
                        let value = t.linear[0].mul(&p[0]).add(&t.linear[1].mul(&p[1]));
                        t.limits[0] <= value && value <= t.limits[1]
                    }) { kept.push(p); }
                }
            }
        }
    }
    kept
}

/// Issue a pointwise support *before* any fourth-current outcome is known.
/// Results refer only to the stated model/boxes and exact IEEE input values.
pub fn predict(edge: Edge, query: Query, ok: Qualifications) -> Result<Forecast, String> {
    if !valid(edge.registered_v) || edge.registered_v[0] == edge.registered_v[1] ||
        !edge.endpoint_a.iter().all(|a| a.is_finite()) || !valid(edge.derivative_a_per_v) ||
        query.anchor_index >= 3 || !query.issue_time.is_finite() || !query.held_time.is_finite() ||
        !valid(query.held_indicated_v) || query.prefix.iter().any(|r| !r.time.is_finite() ||
            !valid(r.indicated_v) || !valid(r.current_a)) ||
        [query.offset_at_anchor_v, query.drift_v_per_time].iter().flatten().any(|&b| !valid(b)) {
        return Err("require finite ordered hard bands, increasing edge endpoints and a valid anchor index".into());
    }
    if !ok.registered_edge_and_slope_bounds || !ok.equivalent_state_and_prefix_on_edge ||
        !ok.common_pointwise_affine_meter_and_clock || !ok.independent_hard_boxes_and_held_aperture {
        return Ok(Forecast::Hold("registered edge, equivalent state, affine meter or independent hard boxes not qualified"));
    }
    let r = &query.prefix;
    if !(r[0].time < r[1].time && r[1].time < r[2].time && r[2].time <= query.issue_time &&
         query.issue_time < query.held_time) {
        return Ok(Forecast::Hold("ordered completed prefix and strictly future query required"));
    }
    let e = edge.registered_v.map(q);
    let sign = match edge.extremum { Extremum::Maximum => q(1.), Extremum::Minimum => q(-1.) };
    let [l, u] = edge.endpoint_a.map(|y| q(y).mul(&sign));
    let [g,h] = pair(q(edge.derivative_a_per_v[0]).mul(&sign), q(edge.derivative_a_per_v[1]).mul(&sign));
    let width = e[1].sub(&e[0]);
    let change = u.sub(&l);
    if change < g.mul(&width) || change > h.mul(&width) { return Ok(Forecast::SourceIncompatible); }
    if g >= q(0.) || h <= q(0.) { return Ok(Forecast::Hold("two oppositely sloped arms required")); }
    let dx = change.sub(&g.mul(&width)).div(&h.sub(&g));
    if dx == q(0.) || dx == width { return Ok(Forecast::Hold("extremum is not strictly internal")); }
    let roof = Roof { x: e[0].add(&dx), y: l.add(&h.mul(&dx)), edge: e, g, h, sign };
    let anchor = query.anchor_index;
    let y: [Band; 3] = std::array::from_fn(|i| pair(q(r[i].current_a[0]).mul(&roof.sign), q(r[i].current_a[1]).mul(&roof.sign)));
    if y[anchor][0] > roof.y { return Ok(Forecast::PrefixIncompatible); }
    if y[anchor][0] != roof.y { return Ok(Forecast::Hold("attained current does not force the global extremum")); }
    let candidates: [Vec<Band>; 3] = std::array::from_fn(|i| roof.inverse(&y[i]));
    if candidates.iter().any(Vec::is_empty) { return Ok(Forecast::PrefixIncompatible); }
    let times = [r[0].time, r[1].time, r[2].time, query.held_time];
    let dt = times.map(|t| q(t).sub(&q(r[anchor].time)));
    let indicated = [r[0].indicated_v, r[1].indicated_v, r[2].indicated_v, query.held_indicated_v].map(|b| b.map(q));
    let mut base = Vec::new();
    for (prior, linear) in [
        (query.offset_at_anchor_v, [q(1.),q(0.)]), (query.drift_v_per_time,[q(0.),q(1.)])
    ] {
        if let Some(p) = prior { base.push(Strip { linear, limits: p.map(q) }); }
    }
    let mut parts = Vec::new();
    let mut branches = Vec::new();
    for x0 in &candidates[0] {
        for x1 in &candidates[1] {
            for x2 in &candidates[2] {
                let spatial = [x0.clone(),x1.clone(),x2.clone()];
                let mut strips = base.clone();
                for j in 0..3 { strips.push(Strip::from_raw(&dt[j], &spatial[j], &indicated[j])); }
                let p = vertices(&strips);
                if p.is_empty() { continue; }
                let values: Vec<_> = p.iter().map(|x| corr(x, &dt[3])).collect();
                let x = [values.iter().min().unwrap().add(&indicated[3][0]),
                         values.iter().max().unwrap().add(&indicated[3][1])];
                if x[0] < roof.edge[0] || x[1] > roof.edge[1] {
                    return Ok(Forecast::Hold("a compatible future coordinate leaves the registered edge"));
                }
                parts.push(roof.image(&x));
                branches.push(Branch { spatial, strips });
            }
        }
    }
    if parts.is_empty() { return Ok(Forecast::PrefixIncompatible); }
    Ok(Forecast::Sharp(SharpSupport { parts: union(parts), roof, branches, dt, indicated }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn qualified() -> Qualifications {
        Qualifications { registered_edge_and_slope_bounds: true, equivalent_state_and_prefix_on_edge: true,
            common_pointwise_affine_meter_and_clock: true, independent_hard_boxes_and_held_aperture: true }
    }
    fn read(time: f64, a: [f64; 2]) -> Read { Read { time, indicated_v: [0.;2], current_a: a } }
    fn basic() -> (Edge, Query) {
        (Edge { registered_v:[0.,4.], endpoint_a:[0.;2], derivative_a_per_v:[-1.,1.], extremum:Extremum::Maximum },
         Query { prefix:[read(0.,[1.5;2]),read(1.,[2.;2]),read(2.,[1.5;2])], anchor_index:1, issue_time:2.,
            held_time:3., held_indicated_v:[0.5;2], offset_at_anchor_v:None, drift_v_per_time:None })
    }
    fn sharp(e: Edge, v: Query) -> SharpSupport {
        match predict(e,v,qualified()).unwrap() { Forecast::Sharp(s)=>s, other=>panic!("{other:?}") }
    }
    fn assert_components(s: &SharpSupport, expected: &[[f64;2]]) {
        assert_eq!(s.components(), expected.iter().map(|a| a.map(|v| [Some(v);2])).collect::<Vec<_>>());
    }
    #[test]
    fn reflected_meter_histories_survive_and_held_sign_cannot_be_sorted_away() {
        let (e,mut v)=basic();
        let s=sharp(e,v);
        assert_components(&s,&[[0.5,0.5],[1.5,1.5]]);
        assert_eq!(s.relation([0.5,1.5]).unwrap(),BandRelation::Intersects);
        assert_eq!(s.relation([1.;2]).unwrap(),BandRelation::Disjoint);
        assert!(s.witness_for_current(1.).unwrap().is_none());
        for (y,b) in [(0.5,0.5),(1.5,-0.5)] {
            let w=s.witness_for_current(y).unwrap().unwrap();
            assert_eq!(w.offset_at_anchor_v,[Some(2.);2]);
            assert_eq!(w.drift_v_per_time,[Some(b);2]);
            assert_eq!(w.attained_indicated_v,[[Some(0.);2],[Some(0.);2],[Some(0.);2],[Some(0.5);2]]);
            assert_eq!(w.currents_a,[[Some(1.5);2],[Some(2.);2],[Some(1.5);2],[Some(y);2]]);
        }
        v.drift_v_per_time=Some([0.,2.]); assert_components(&sharp(e,v),&[[0.5,0.5]]);
        v.drift_v_per_time=Some([-2.,0.]); assert_components(&sharp(e,v),&[[1.5,1.5]]);
    }
    #[test]
    fn raw_hard_bands_bridge_only_at_equality_or_an_attained_cusp() {
        let (e,mut v)=basic();
        for i in [0,2] {v.prefix[i].current_a=[1.4375,1.5625];}
        v.held_indicated_v=[0.375,0.625]; // d=1/2, rho=1/4.
        assert_components(&sharp(e,v),&[[0.25,0.75],[1.25,1.75]]);
        v.held_indicated_v=[0.125,0.375]; // d=rho: closed contact is real.
        assert_components(&sharp(e,v),&[[0.5,1.5]]);
        for i in [0,2] {v.prefix[i].current_a=[1.5,2.];}
        v.held_indicated_v=[-0.5,0.5];
        assert_components(&sharp(e,v),&[[0.5,2.]]);
    }
    #[test]
    fn uncertain_anchor_indication_changes_branches_without_decoupling_offset_from_drift() {
        let (e,mut v)=basic();
        v.prefix[1].indicated_v=[-0.5,0.5];
        v.held_indicated_v=[0.25;2];
        let s=sharp(e,v);
        assert_components(&s,&[[0.75,0.75],[1.25,1.25],[1.75,1.75]]);
        // The Cartesian relaxation a in [1.5,2.5], b in [-.5,.5]
        // includes 1; no common raw meter can attain it.
        assert!(s.witness_for_current(1.).unwrap().is_none());
        let w=s.witness_for_current(1.75).unwrap().unwrap();
        assert_eq!(w.offset_at_anchor_v,[Some(1.5);2]); assert_eq!(w.drift_v_per_time,[Some(0.);2]);
        assert_eq!(w.attained_indicated_v[1],[Some(0.5);2]);
        // Change displayed voltage origin and absolute time origin, not physics.
        for r in &mut v.prefix {r.indicated_v=r.indicated_v.map(|x|x+8.);r.time-=10.;}
        v.held_indicated_v=v.held_indicated_v.map(|x|x+8.);v.issue_time-=10.;v.held_time-=10.;
        assert_eq!(sharp(e,v).components(),s.components());
    }
    #[test]
    fn unequal_slopes_and_irregular_clock_select_one_orientation_for_peak_or_trough() {
        let (mut e,mut v)=basic();
        e.registered_v=[0.,6.];e.derivative_a_per_v=[-1.,2.];
        v.prefix=[read(-1.,[3.5;2]),read(0.,[4.,4.5]),read(2.,[3.5;2])];
        v.held_indicated_v=[0.25;2];v.issue_time=2.;v.held_time=3.;
        let s=sharp(e,v);assert_components(&s,&[[3.,3.]]);
        let w=s.witness_for_current(3.).unwrap().unwrap();
        assert_eq!(w.drift_v_per_time,[Some(0.25);2]);
        assert_eq!(w.registered_v,[[Some(1.75);2],[Some(2.);2],[Some(2.5);2],[Some(3.);2]]);
        e.extremum=Extremum::Minimum;e.derivative_a_per_v=[-2.,1.];
        for r in &mut v.prefix {let [a,b]=r.current_a;r.current_a=[-b,-a];}
        assert_components(&sharp(e,v),&[[-3.,-3.]]);
    }
    #[test]
    fn exact_scoring_keeps_nonrepresentable_singleton_out_of_both_neighbors() {
        let (e,mut v)=basic();
        v.anchor_index=0;v.prefix=[read(0.,[2.;2]),read(3.,[1.;2]),read(6.,[0.;2])];
        v.drift_v_per_time=Some([0.,1.]);v.issue_time=6.;v.held_time=7.;v.held_indicated_v=[-2.;2];
        let s=sharp(e,v);let exact=q(5.).div(&q(3.)).bracket();
        assert_eq!(s.components(),vec![[exact,exact]]);
        let [Some(lo),Some(hi)]=exact else {panic!()}; assert_eq!(lo.to_bits()+1,hi.to_bits());
        assert_eq!(s.relation([lo,hi]).unwrap(),BandRelation::Intersects);
        for x in [lo,hi] {assert_eq!(s.relation([x;2]).unwrap(),BandRelation::Disjoint);}
    }
    #[test]
    fn hold_is_distinct_from_incompatible_and_no_hidden_extrapolation_or_chronology() {
        let (e,v)=basic();
        let mut x=v;x.held_indicated_v=[1.25;2];
        assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::Hold(_))); // one of two compatible b values leaves edge
        let mut x=v;x.prefix[1].current_a=[1.9,2.];assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::Hold(_)));
        let mut x=v;x.prefix[1].current_a=[2.01,2.1];assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::PrefixIncompatible));
        let mut x=v;x.prefix[0].current_a=[0.25;2];assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::PrefixIncompatible));
        let mut x=v;x.issue_time=x.held_time;assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::Hold(_)));
        let mut x=v;x.prefix[2].time=x.prefix[1].time;assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::Hold(_)));
        let mut x=v;x.offset_at_anchor_v=Some([0.,1.]);assert!(matches!(predict(e,x,qualified()).unwrap(),Forecast::PrefixIncompatible));
        let mut bad=e;bad.endpoint_a=[0.,6.];assert!(matches!(predict(bad,v,qualified()).unwrap(),Forecast::SourceIncompatible));
        let mut bad=e;bad.endpoint_a=[0.,4.];assert!(matches!(predict(bad,v,qualified()).unwrap(),Forecast::Hold(_)));
        let mut x=v;x.anchor_index=3;assert!(predict(e,x,qualified()).is_err());
        let mut x=v;x.prefix[2].current_a=[f64::NAN;2];assert!(predict(e,x,qualified()).is_err());
        let mut x=v;x.held_indicated_v=[1.,-1.];assert!(predict(e,x,qualified()).is_err());
        let mut ok=qualified();ok.common_pointwise_affine_meter_and_clock=false;
        assert!(matches!(predict(e,v,ok).unwrap(),Forecast::Hold(_)));
    }
    #[test]
    fn independent_lattice_of_raw_meters_matches_all_held_grid_queries() {
        // Direct forward generator, not the inverse-strip/vertex algorithm:
        // enumerate raw b in 1/32 and future raw v in 1/16. Exact for this
        // finite probe design: flank feasibility endpoints are multiples of
        // 1/8, x4 = 2 + 2*b + v; every attainable held 1/16 knot has a grid
        // witness. The same b must realize *both* original flank readouts.
        let (e,v)=basic();
        let bands=[(10,12),(12,12),(12,14),(8,12),(13,15)];
        let mut counts=[0;3];
        for &(lo0,hi0) in &bands {for &(lo2,hi2) in &bands {
            for d in [-12,-8,0,4,8,12] {for eta in [0,2] {
                let mut x=v;
                x.prefix[0].current_a=[lo0 as f64/8.,hi0 as f64/8.];
                x.prefix[2].current_a=[lo2 as f64/8.,hi2 as f64/8.];
                x.held_indicated_v=[(d-eta) as f64/16.,(d+eta) as f64/16.];
                let mut outcome=[false;33];let mut out_of_edge=false;let mut prefix_exists=false;
                for b in -64i32..=64 {
                    let left=64-(-b).abs();let right=64-b.abs();
                    if left<lo0*4 || left>hi0*4 || right<lo2*4 || right>hi2*4 {continue}
                    prefix_exists=true;
                    for raw in d-eta..=d+eta {
                        let local=32+b+raw;
                        if !(0..=64).contains(&local) {out_of_edge=true;continue}
                        let y=32-(local-32).abs();outcome[y as usize]=true;
                    }
                }
                match predict(e,x,qualified()).unwrap() {
                    Forecast::PrefixIncompatible=>{assert!(!prefix_exists);counts[0]+=1;}
                    Forecast::Hold(_)=>{assert!(prefix_exists && out_of_edge);counts[1]+=1;}
                    Forecast::Sharp(s)=>{
                        assert!(prefix_exists && !out_of_edge);counts[2]+=1;
                        for (i,&present) in outcome.iter().enumerate() {
                            assert_eq!(s.relation([i as f64/16.;2]).unwrap()==BandRelation::Contained,present);
                        }
                    }
                    other=>panic!("{other:?}"),
                }
            }}
        }}
        assert_eq!(counts.iter().sum::<i32>(),300);assert!(counts.iter().all(|&n| n>0));
    }
}
