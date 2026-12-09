//! Exact partial identification of one common cubic fixture drop from frozen
//! terminal secants. The independent physical input for each admitted pair
//! is its increasing intrinsic-voltage orientation and (optionally) a closed
//! interval for its intrinsic current/voltage slope. A voltage gap, a
//! reversed sweep, or a derivative band inferred from the very same reads
//! is not such a certificate. No source value in an unsampled gap is filled.
//!
//! For H(i)=r*i+k*i^3, put d=V1-V0, a=I1-I0, b=I1^3-I0^3.
//! The intrinsic spacing D=d-a*r-b*k must be strictly positive. A certified
//! local slope band [m,M] gives m*D <= a <= M*D, even for signed currents
//! or a negative incremental slope. These are affine half-planes in (r,k).
//! The result is sharp for precisely the declared secant constraints. It is
//! not evidence of a unique physical law or a qualification of the fixture.

use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponFit, LeadCouponStatus};

type Point = [Rat; 2];

#[derive(Clone, Copy, Debug)]
pub struct SourceSecant {
    /// Endpoints in independently established increasing intrinsic voltage
    /// order (not necessarily acquisition order or increasing port voltage).
    pub port_v: [f64; 2],
    pub current_a: [f64; 2],
    /// false with no slope certificate denotes a gap: it imposes no cut.
    pub increasing_local: bool,
    /// Intrinsic secant slope in A/V, inclusive; None means orientation only.
    pub slope_bounds: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecantStatus {
    Feasible,
    Incompatible,
    Unqualified,
    NoSourceEdges,
    FixtureIncompatible,
}

impl SecantStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Feasible => "feasible",
            Self::Incompatible => "incompatible_secants",
            Self::Unqualified => "hold_unqualified",
            Self::NoSourceEdges => "hold_no_source_edges",
            Self::FixtureIncompatible => "incompatible_fixture",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SecantProjection {
    /// Two directed binary64 neighbors of each exact endpoint. These are
    /// equal only when representable; attainment belongs to the exact limit.
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
    pub lower_attained: bool,
    pub upper_attained: bool,
}

#[derive(Clone, Debug)]
pub struct SecantRegion {
    pub status: SecantStatus,
    pub used_edges: usize,
    /// Original zero-based edge indices forming a deletion-minimal
    /// contradiction relative to the entire supplied fixture/prior, not a
    /// unique physical culprit. No reads from held data participate.
    pub witness_edges: Vec<usize>,
    pub r_projection: Option<SecantProjection>,
    pub k_projection: Option<SecantProjection>,
    /// Coordinate brackets of ONE rational feasible parameter pair.
    /// Arbitrary corners of the displayed rectangle need not be feasible.
    pub witness: Option<[[Option<f64>; 2]; 2]>,
    closure: Vec<Point>,
    strict: Vec<Plane>,
}

#[derive(Clone, Debug)]
struct Plane {
    a: Rat,
    b: Rat,
    c: Rat,
    strict: bool,
}

impl Plane {
    fn test_strict(&self, p: &Point) -> bool {
        self.a.mul(&p[0]).add(&self.b.mul(&p[1])) < self.c
    }
}

#[derive(Debug)]
struct Cuts {
    index: usize,
    planes: Vec<Plane>,
}

fn finite_pair(v: [f64; 2]) -> bool {
    v[0].is_finite() && v[1].is_finite()
}
fn ordered(v: [f64; 2]) -> bool {
    finite_pair(v) && v[0] <= v[1]
}
fn z() -> Rat {
    Rat::from_i64(0)
}
fn cube(x: &Rat) -> Rat {
    x.mul(x).mul(x)
}

fn make_cuts(edges: &[SourceSecant]) -> Result<Vec<Cuts>, String> {
    if edges.len() > 128 {
        return Err("at most 128 registered source secants".into());
    }
    let mut cuts = Vec::new();
    for (index, edge) in edges.iter().enumerate() {
        if !finite_pair(edge.port_v) || !finite_pair(edge.current_a) {
            return Err(format!("edge {index}: finite terminal readings required"));
        }
        if let Some(s) = edge.slope_bounds {
            if !edge.increasing_local || !ordered(s) {
                return Err(format!("edge {index}: a finite ordered slope band needs an independently oriented edge"));
            }
        }
        if !edge.increasing_local {
            continue;
        }
        let [i0, i1] = edge.current_a.map(Rat::from_f64);
        let [v0, v1] = edge.port_v.map(Rat::from_f64);
        let d = v1.sub(&v0);
        let a = i1.sub(&i0);
        let b = cube(&i1).sub(&cube(&i0));
        let mut planes = vec![Plane { a: a.clone(), b: b.clone(), c: d.clone(), strict: true }];
        if let Some([m, big_m]) = edge.slope_bounds.map(|s| s.map(Rat::from_f64)) {
            planes.push(Plane {
                a: z().sub(&m.mul(&a)),
                b: z().sub(&m.mul(&b)),
                c: a.sub(&m.mul(&d)),
                strict: false,
            });
            planes.push(Plane {
                a: big_m.mul(&a),
                b: big_m.mul(&b),
                c: big_m.mul(&d).sub(&a),
                strict: false,
            });
        }
        cuts.push(Cuts { index, planes });
    }
    Ok(cuts)
}

fn rectangle(r: [f64; 2], k: [f64; 2]) -> Vec<Point> {
    let mut points = Vec::new();
    for [x, y] in [[r[0],k[0]], [r[1],k[0]], [r[1],k[1]], [r[0],k[1]]] {
        let p = [Rat::from_f64(x), Rat::from_f64(y)];
        if !points.contains(&p) {
            points.push(p);
        }
    }
    points
}

// A point in the relative interior of a bounded convex hull. Three
// affinely independent vertices suffice in the plane; using their centroid
// avoids accumulating unrelated large denominators from an entire polygon.
fn relative_interior(poly: &[Point]) -> Option<Point> {
    let p = poly.first()?;
    let Some(q) = poly.iter().find(|q| *q != p) else { return Some(p.clone()); };
    let dx = q[0].sub(&p[0]);
    let dy = q[1].sub(&p[1]);
    if let Some(s) = poly.iter().find(|s|
        dx.mul(&s[1].sub(&p[1])) != dy.mul(&s[0].sub(&p[0]))
    ) {
        let n = Rat::from_i64(3);
        Some(std::array::from_fn(|i| p[i].add(&q[i]).add(&s[i]).div(&n)))
    } else {
        // p,q need not be the segment endpoints: any interior of a
        // nontrivial subsegment lies strictly inside the original segment.
        let n = Rat::from_i64(2);
        Some(std::array::from_fn(|i| p[i].add(&q[i]).div(&n)))
    }
}

fn inside_stricts(poly: &[Point], strict: &[Plane]) -> Option<Point> {
    relative_interior(poly).filter(|p| strict.iter().all(|h| h.test_strict(p)))
}

fn intersection(base: &[Point], groups: &[&Cuts]) -> (Vec<Point>, Vec<Plane>) {
    let mut poly = base.to_vec();
    let mut strict = Vec::new();
    for g in groups {
        for h in &g.planes {
            poly = clip_closed(&poly, &h.a, &h.b, &h.c);
            if poly.is_empty() {
                return (poly, strict);
            }
            if h.strict {
                strict.push(h.clone());
            }
        }
    }
    (poly, strict)
}

fn admits(base: &[Point], groups: &[&Cuts]) -> bool {
    let (poly, strict) = intersection(base, groups);
    inside_stricts(&poly, &strict).is_some()
}

fn projection(poly: &[Point], strict: &[Plane], coord: usize) -> SecantProjection {
    let lo = poly.iter().map(|p| &p[coord]).min().unwrap();
    let hi = poly.iter().map(|p| &p[coord]).max().unwrap();
    let attained = |bound: &Rat| {
        let face: Vec<_> = poly.iter().filter(|p| &p[coord] == bound).cloned().collect();
        inside_stricts(&face, strict).is_some()
    };
    SecantProjection {
        lower: lo.bracket(), upper: hi.bracket(),
        lower_attained: attained(lo), upper_attained: attained(hi),
    }
}

fn empty(status: SecantStatus, used_edges: usize) -> SecantRegion {
    SecantRegion { status, used_edges, witness_edges: vec![], r_projection: None,
        k_projection: None, witness: None, closure: vec![], strict: vec![] }
}

fn project(base: &[Point], groups: &[Cuts]) -> SecantRegion {
    if groups.is_empty() {
        return empty(SecantStatus::NoSourceEdges, 0);
    }
    let mut active: Vec<_> = groups.iter().collect();
    let (poly, strict) = intersection(base, &active);
    if let Some(p) = inside_stricts(&poly, &strict) {
        return SecantRegion {
            status: SecantStatus::Feasible, used_edges: groups.len(), witness_edges: vec![],
            r_projection: Some(projection(&poly, &strict, 0)),
            k_projection: Some(projection(&poly, &strict, 1)),
            witness: Some([p[0].bracket(), p[1].bracket()]),
            closure: poly, strict,
        };
    }
    // Monotonicity gives a deletion-minimal conflicting subset in one pass.
    // Helly in the plane applies also to a finite family of non-closed convex
    // sets; at most three source edges are needed conditional on the base.
    let mut i = 0;
    while i < active.len() {
        let keep = active.remove(i);
        if admits(base, &active) {
            active.insert(i, keep);
            i += 1;
        }
    }
    debug_assert!(active.len() <= 3);
    let mut out = empty(SecantStatus::Incompatible, groups.len());
    out.witness_edges = active.iter().map(|g| g.index).collect();
    out
}

/// Sharp feasible set on a finite declared closed rectangle. Signed priors
/// are allowed here; nonnegative passive-lead priors must be declared by the
/// caller. No oriented edges is a HOLD rather than a source-derived result.
pub fn project_source_secants(
    r_prior: [f64; 2], k_prior: [f64; 2], edges: &[SourceSecant], qualified: bool
) -> Result<SecantRegion, String> {
    if !ordered(r_prior) || !ordered(k_prior) {
        return Err("finite ordered closed lead priors required".into());
    }
    let groups = make_cuts(edges)?;
    if !qualified {
        return Ok(empty(SecantStatus::Unqualified, 0));
    }
    Ok(project(&rectangle(r_prior,k_prior), &groups))
}

/// Condition the source on the actual coupled feasible polygon from the
/// independent coupon experiment. No marginal-box reconstitution, rounded
/// coupon vertices, or held source outcomes are used.
pub fn condition_coupon_secants(
    fit: &LeadCouponFit, edges: &[SourceSecant], qualified: bool
) -> Result<SecantRegion, String> {
    let groups = make_cuts(edges)?;
    if !qualified || fit.status == LeadCouponStatus::Unqualified {
        return Ok(empty(SecantStatus::Unqualified, 0));
    }
    if fit.status == LeadCouponStatus::Incompatible {
        return Ok(empty(SecantStatus::FixtureIncompatible, 0));
    }
    Ok(project(fit.exact_vertices(), &groups))
}

impl SecantRegion {
    /// True only if the same pair belongs to the fixture and every source
    /// secant. Returns None for HOLD; false for an established conflict.
    pub fn contains_lead(&self, r: f64, k: f64) -> Result<Option<bool>, String> {
        self.intersects_box([r,r], [k,k])
    }

    /// Joint intersection with a closed candidate rectangle, respecting
    /// strict local-voltage order. Two overlapping marginal projections
    /// are not sufficient for a common witness.
    pub fn intersects_box(&self, r: [f64;2], k: [f64;2]) -> Result<Option<bool>, String> {
        if !ordered(r) || !ordered(k) {
            return Err("finite ordered lead query bands required".into());
        }
        match self.status {
            SecantStatus::Unqualified | SecantStatus::NoSourceEdges => return Ok(None),
            SecantStatus::FixtureIncompatible | SecantStatus::Incompatible => return Ok(Some(false)),
            SecantStatus::Feasible => (),
        }
        let mut poly = self.closure.clone();
        let one = Rat::from_i64(1);
        let neg = Rat::from_i64(-1);
        for (a,b,c) in [(neg.clone(),z(),z().sub(&Rat::from_f64(r[0]))),
                        (one.clone(),z(),Rat::from_f64(r[1])),
                        (z(),neg,z().sub(&Rat::from_f64(k[0]))),
                        (z(),one,Rat::from_f64(k[1]))] {
            poly = clip_closed(&poly,&a,&b,&c);
            if poly.is_empty() { return Ok(Some(false)); }
        }
        Ok(Some(inside_stricts(&poly, &self.strict).is_some()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind};
    fn edge(v: [f64; 2], i: [f64; 2], s: Option<[f64; 2]>) -> SourceSecant {
        SourceSecant { port_v: v, current_a: i, slope_bounds: s, increasing_local: true }
    }
    fn q(r: [f64; 2], k: [f64; 2], e: &[SourceSecant]) -> SecantRegion {
        project_source_secants(r, k, e, true).unwrap()
    }
    fn bin(x: f64) -> [Option<f64>;2] { [Some(x);2] }

    #[test]
    fn strict_orientation_removes_whole_edge_but_not_nearby_points() {
        let a = q([0.,1.], [0.,1.], &[edge([0.,1.],[0.,1.],None)]);
        assert_eq!(a.status, SecantStatus::Feasible);
        let p = a.r_projection.as_ref().unwrap();
        assert_eq!((p.lower,p.upper,p.lower_attained,p.upper_attained),
            (bin(0.),bin(1.),true,false));
        assert_eq!(p, a.k_projection.as_ref().unwrap());
        assert_eq!(a.contains_lead(0.5,0.5), Ok(Some(false)));
        assert_eq!(a.contains_lead(f64::from_bits(0.5_f64.to_bits()-1),0.5), Ok(Some(true)));
        assert_eq!(a.intersects_box([0.8,1.],[0.8,1.]), Ok(Some(false)));
        assert_eq!(a.intersects_box([0.5,1.],[0.25,1.]), Ok(Some(true)));
        assert!(a.witness.is_some());
    }

    #[test]
    fn clipped_face_can_have_no_attained_vertices_but_attained_interior() {
        // With k fixed to zero, full admissible r is (0,1). The local-order
        // cuts on (0 -> 1) and (1 -> 0) are chosen to point oppositely.
        let cuts = [
            edge([0.,1.],[0.,1.],None),   // r+k<1
            edge([0.,0.],[1.,0.],None),   // r+k>0
        ];
        let a = q([0.,1.], [0.,0.], &cuts);
        let p = a.r_projection.as_ref().unwrap();
        assert_eq!((p.lower_attained,p.upper_attained),(false,false));
        let k = a.k_projection.as_ref().unwrap();
        assert_eq!((k.lower_attained,k.upper_attained), (true,true));
        assert_eq!(a.witness,Some([bin(0.5),bin(0.)]));
        assert_eq!(a.intersects_box([0.,0.],[0.,0.]),Ok(Some(false)));
        assert_eq!(a.intersects_box([1.,1.],[0.,0.]),Ok(Some(false)));
    }

    #[test]
    fn certified_slope_band_is_closed_and_applies_with_its_sign() {
        let a = q([0.,2.], [0.,2.], &[edge([0.,2.],[0.,1.],Some([1.,2.]))]);
        // 1 <= r+k <= 3/2. All four coordinate extrema are attained.
        let p = a.k_projection.as_ref().unwrap();
        assert_eq!((p.lower,p.upper,p.lower_attained,p.upper_attained),
            (bin(0.),bin(1.5),true,true));
        for (r,k,want) in [(0.5,0.5,true),(1.,0.5,true),(0.25,0.5,false),(1.25,0.5,false)] {
            assert_eq!(a.contains_lead(r,k), Ok(Some(want)));
        }
        // Negative incremental slope and decreasing terminal voltage:
        // I=1 -> 0, V=0 -> -1 implies D=-1+r+k=1 at slope -1.
        let b = q([0.,3.], [0.,3.], &[edge([0.,-1.],[1.,0.],Some([-1.,-1.]))]);
        assert_eq!(b.contains_lead(1.5,0.5), Ok(Some(true)));
        assert_eq!(b.contains_lead(1.,0.5), Ok(Some(false)));
        assert_eq!(b.contains_lead(0.,0.), Ok(Some(false)));
    }

    #[test]
    fn two_signed_current_endpoints_are_cubed_before_differencing() {
        // (-1)^3 - (-2)^3 = 7, not (-1+2)^3. r+7k=8.
        let a = q([0.,16.], [0.,16.], &[edge([0.,9.],[-2.,-1.],Some([1.,1.]))]);
        assert_eq!(a.contains_lead(1.,1.), Ok(Some(true)));
        assert_eq!(a.contains_lead(7.,1.), Ok(Some(false)));
        assert_eq!(a.r_projection.as_ref().unwrap().upper, bin(8.));
        let p = a.k_projection.as_ref().unwrap();
        let near: f64 = 8./7.;
        assert_eq!(p.upper, [Some(near), Some(f64::from_bits(near.to_bits()+1))]);
        assert!(p.upper_attained);  // true for exact 8/7, not its printed float
        assert_eq!(a.contains_lead(0.,near), Ok(Some(false)));
        assert_eq!(a.intersects_box([0.,0.], [near,f64::from_bits(near.to_bits()+1)]), Ok(Some(true)));
    }

    #[test]
    fn constant_rows_use_exact_strict_order_not_an_epsilon() {
        let tiny = f64::from_bits(1);
        let good = edge([0.,tiny],[1.,1.],Some([-1.,1.]));
        assert_eq!(q([7.,7.],[2.,2.],&[good]).witness,Some([bin(7.),bin(2.)]));
        let eq = edge([0.,0.],[1.,1.],Some([-1.,1.]));
        let ill = q([0.,1.],[0.,1.],&[good,eq]);
        assert_eq!(ill.status, SecantStatus::Incompatible);
        assert_eq!(ill.witness_edges,vec![1]);
        let wrong = edge([0.,tiny],[1.,1.],Some([tiny,1.]));
        assert_eq!(q([0.,1.],[0.,1.],&[wrong]).status, SecantStatus::Incompatible);
    }

    #[test]
    fn subnormal_cube_still_excludes_zero_and_overflowing_deltas_remain_finite_rationals() {
        // With r=1, d=a=-2^-1074 and b=-2^-3222, the intrinsic
        // distance is positive at every k>0, never at zero.
        let tiny = f64::from_bits(1);
        let a = q([1.,1.], [0.,1.], &[edge([tiny,0.],[tiny,0.],None)]);
        let k = a.k_projection.as_ref().unwrap();
        assert_eq!((k.lower,k.upper,k.lower_attained,k.upper_attained),
            (bin(0.),bin(1.),false,true));
        assert_eq!(a.contains_lead(1.,tiny), Ok(Some(true)));
        assert_eq!(a.contains_lead(1.,0.), Ok(Some(false)));
        // Even d and a exceed the binary64 range. Across these finite
        // observations the zero fixture has exact unit slope.
        let m = f64::MAX;
        let b = q([0.,0.],[0.,0.], &[edge([-m,m],[-m,m],Some([1.,1.]))]);
        assert_eq!(b.witness,Some([bin(0.),bin(0.)]));
    }

    #[test]
    fn genuine_three_way_conflict_despite_all_three_pairwise_witnesses() {
        // Equality bands imply r+k=3, r+4k=6, r+9k=9. Any pair meets in
        // the registered square but all three cannot share one lead.
        let gap = SourceSecant { increasing_local:false, ..edge([8.,-5.],[9.,-1.],None) };
        let e = [
            gap, edge([0.,4.],[0.,1.],Some([1.,1.])),
            edge([0.,14.],[0.,2.],Some([1.,1.])),
            edge([0.,30.],[0.,3.],Some([1.,1.])),
            edge([0.,100.],[0.,1.],None),
        ];
        let a = q([0.,10.], [0.,10.], &e);
        assert_eq!(a.status, SecantStatus::Incompatible);
        assert_eq!(a.used_edges, 4);
        assert_eq!(a.witness_edges, vec![1,2,3]);
        assert_eq!(a.contains_lead(1.,2.),Ok(Some(false)));
        for skip in [1,2,3] {
            let other:Vec<_> = e.iter().enumerate().filter(|(i,_)| *i!=skip).map(|(_,x)|*x).collect();
            assert_eq!(q([0.,10.],[0.,10.],&other).status, SecantStatus::Feasible);
        }
    }

    #[test]
    fn prior_and_unqualified_inputs_never_invent_edges() {
        let gap = SourceSecant{increasing_local:false,..edge([8.,-5.],[9.,-1.],None)};
        let a = q([0.,1.],[0.,1.], &[gap]);
        assert_eq!((a.status,a.used_edges),(SecantStatus::NoSourceEdges,0));
        assert_eq!(a.contains_lead(0.,0.),Ok(None));
        assert!(a.intersects_box([1.,0.],[0.,0.]).is_err());
        let held = project_source_secants([0.,1.],[0.,1.],&[edge([0.,1.],[0.,0.],Some([0.,0.]))],false).unwrap();
        assert_eq!((held.status,held.witness),(SecantStatus::Unqualified,None));
        assert_eq!(held.contains_lead(0.,0.),Ok(None));
        let bad = SourceSecant{slope_bounds:Some([0.,1.]),..gap};
        assert!(project_source_secants([0.,1.],[0.,1.],&[bad],true).is_err());
        for s in [Some([2.,1.]), Some([0., f64::INFINITY])] {
            assert!(project_source_secants([0.,1.],[0.,1.],&[edge([0.,1.],[0.,1.],s)],true).is_err());
        }
        assert!(project_source_secants([0.,1.],[0.,1.],&[edge([0.,f64::NAN],[0.,1.],None)],true).is_err());
        assert!(project_source_secants([0.,f64::INFINITY],[0.,1.],&[],true).is_err());
    }

    #[test]
    fn joint_coupon_and_source_cannot_use_different_witnesses() {
        let short = LeadCoupon { id: "same-plane".to_owned(), kind: LeadCouponKind::MetalShort,
            current_a:[1.,1.], voltage_v:[1.,1.], qualified:true };
        let fit = fit_lead_coupon([0.,1.],[0.,1.],&[short],true).unwrap();
        let e = edge([0.,1.],[0.,1.],None); // independently, r+k<1.
        assert_eq!(fit.status,LeadCouponStatus::Feasible); // r+k=1.
        assert_eq!(q([0.,1.],[0.,1.],&[e]).status,SecantStatus::Feasible);
        let joint = condition_coupon_secants(&fit,&[e],true).unwrap();
        assert_eq!((joint.status,joint.witness_edges), (SecantStatus::Incompatible,vec![0]));
        let e2 = edge([0.,4.],[0.,2.],None); // r+4k<2 -> on coupon k<1/3.
        let joint2 = condition_coupon_secants(&fit,&[e2],true).unwrap();
        assert_eq!(joint2.contains_lead(0.75,0.25),Ok(Some(true)));
        assert_eq!(joint2.contains_lead(0.5,0.5),Ok(Some(false)));
        let kp = joint2.k_projection.as_ref().unwrap();
        assert!(!kp.upper_attained);
        let rp = joint2.r_projection.as_ref().unwrap();
        assert!(!rp.lower_attained);
        assert!(rp.upper_attained && kp.lower_attained);
        let nofit = fit_lead_coupon([0.,0.],[0.,0.],&[LeadCoupon {id:"impossible".into(),
            kind:LeadCouponKind::MetalShort,current_a:[1.,1.],voltage_v:[1.,1.],qualified:true}],true).unwrap();
        assert_eq!(condition_coupon_secants(&nofit,&[e],true).unwrap().status,SecantStatus::FixtureIncompatible);
    }

    #[test]
    fn exact_dyadic_model_replay_checks_joint_classification_not_only_true_leads() {
        // Compare exact predicate to unexpanded de-embedding on integer data
        // (all operations below are small exactly representable quarter-units).
        for rr in 0..=2 {
            for kk in 0..=2 {
                let physical = |i: f64| i + f64::from(rr)*i + f64::from(kk)*i*i*i;
                let e: Vec<_> = [(-2.,-1.),(-1.,1.),(0.,2.)].iter().map(|&(l,h)|
                    edge([physical(l),physical(h)],[l,h],Some([0.5,2.]))).collect();
                let fit = q([0.,2.],[0.,2.],&e);
                assert_eq!(fit.contains_lead(f64::from(rr),f64::from(kk)), Ok(Some(true)));
                for ir in 0..=8 { for ik in 0..=8 {
                    let r = f64::from(ir)/4.; let k = f64::from(ik)/4.;
                    let truth = e.iter().all(|s| {
                        let x = |j:usize| {let i=s.current_a[j]; s.port_v[j]-r*i-k*i*i*i};
                        let space=x(1)-x(0); let di=s.current_a[1]-s.current_a[0];
                        space>0. && 0.5*space<=di && di<=2.*space
                    });
                    assert_eq!(fit.contains_lead(r,k),Ok(Some(truth)));
                }}
            }
        }
    }
}
