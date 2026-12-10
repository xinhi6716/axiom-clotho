//! A signed range bridge from four independently acquired reference reads.
//!
//! Register two attained operators A and B on the *same* reference and route.
//! In pre-low, pre-high, post-low, post-high order the raw voltages are
//! `x, x+d+u, x+d+s+h, x+s+v`: x is the pre A level, d the pre B−A
//! contrast, s the change in A, h the change in the B−A contrast, and u,v
//! the high-minus-low offsets in the two calibration epochs. The low-range
//! baseline is the reference level; its drift must be included in s,h.
//! The raw bands and the separate hard bounds on d,s,h,u,v are closed.
//! The sharp result is a joint bias polygon, including an attainable witness
//! at either signed-jump endpoint. This is no extrapolation to another time,
//! assumption that equal mean currents imply equal operators, or certificate
//! of instrument stability. All binary64 inputs are treated exactly.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::clip_closed;

type Pair = [Rat; 2];
pub type Exact = (bool, Vec<String>);
pub type ExactPair = [Exact; 2];

#[derive(Clone, Copy, Debug)]
pub struct SwappedReference {
    /// Independent hard bands in [pre-low A, pre-high B, post-low B, post-high A] order.
    pub raw_v: [[f64; 2]; 4],
    pub pre_shape_v: Option<[f64; 2]>,
    pub baseline_drift_v: Option<[f64; 2]>,
    pub shape_drift_v: Option<[f64; 2]>,
    pub pre_zero_v: Option<[f64; 2]>,
    pub post_zero_v: Option<[f64; 2]>,
    /// Requires independent standards/priors, swapped attained operators and
    /// the declared stable relative offsets within their calibration epochs.
    pub qualified: bool,
}

#[derive(Clone, Debug)]
struct Frozen {
    raw: [Pair; 4],
    d: Pair,
    s: Pair,
    h: Pair,
    u: Pair,
    v: Pair,
    // Projected physical levels P = x+d (pre B), Q = x+s (post A).
    levels: Vec<Pair>,
}

#[derive(Clone, Debug)]
pub struct SwappedCalibration {
    status: &'static str,
    domain: Vec<Pair>,
    frozen: Option<Frozen>,
}

fn band(v: [f64; 2]) -> Result<Pair, String> {
    if !v.iter().all(|x| x.is_finite()) || v[0] > v[1] {
        return Err("reference and offset bands must be finite and ordered".into());
    }
    Ok(v.map(Rat::from_f64))
}

fn sum(a: &Pair, b: &Pair) -> Pair {
    [a[0].add(&b[0]), a[1].add(&b[1])]
}
fn diff(a: &Pair, b: &Pair) -> Pair {
    [a[0].sub(&b[1]), a[1].sub(&b[0])]
}
fn meet(a: Pair, b: &Pair) -> Pair {
    [a[0].clone().max(b[0].clone()), a[1].clone().min(b[1].clone())]
}
fn point(a: &Rat) -> Pair { [a.clone(), a.clone()] }

fn rectangle(a: &Pair, b: &Pair) -> Vec<Pair> {
    if a[0] > a[1] || b[0] > b[1] { return Vec::new(); }
    let mut corners = vec![[a[0].clone(), b[0].clone()], [a[1].clone(), b[0].clone()],
                           [a[1].clone(), b[1].clone()], [a[0].clone(), b[1].clone()]];
    corners.dedup();
    if corners.len() > 1 && corners.first() == corners.last() { corners.pop(); }
    corners
}

fn strip(p: &[Pair], a: i64, b: i64, interval: &Pair) -> Vec<Pair> {
    let hi = clip_closed(p, &Rat::from_i64(a), &Rat::from_i64(b), &interval[1]);
    clip_closed(&hi, &Rat::from_i64(-a), &Rat::from_i64(-b), &Rat::from_i64(0).sub(&interval[0]))
}

// x lies simultaneously in A, P−D, Q−S, P+Q−T. In one dimension,
// common intersection is equivalent to all pairwise intersections. Those
// six pairs are exactly the following four axis/diagonal bounds, with
// each axis obtained twice. Finite bounds include collapsed edges/points.
fn levels(raw: &[Pair; 4], d: &Pair, s: &Pair, h: &Pair) -> Vec<Pair> {
    let a = &raw[0];
    let t = diff(&raw[2], h);
    let p = meet(sum(a, d), &diff(&t, s));
    let q = meet(sum(a, s), &diff(&t, d));
    let pq = strip(&rectangle(&p, &q), 1, 1, &sum(a, &t));
    strip(&pq, 1, -1, &diff(d, s))
}

fn support<F: Fn(&Pair) -> Rat>(polygon: &[Pair], f: F) -> Pair {
    let first = f(&polygon[0]);
    polygon.iter().skip(1).fold([first.clone(), first], |[lo, hi], p| {
        let x = f(p);
        [lo.min(x.clone()), hi.max(x)]
    })
}

fn empty(status: &'static str) -> SwappedCalibration {
    SwappedCalibration { status, domain: Vec::new(), frozen: None }
}

pub fn calibrate_swapped_reference(q: &SwappedReference) -> Result<SwappedCalibration, String> {
    let [l0, h0, l1, h1] = q.raw_v;
    let raw = [band(l0)?, band(h0)?, band(l1)?, band(h1)?];
    // Never allow malformed supplied bounds to hide behind a qualification flag.
    let bounds = [q.pre_shape_v, q.baseline_drift_v, q.shape_drift_v, q.pre_zero_v, q.post_zero_v];
    let [d, s, h, u, v] = bounds.map(|b| b.map(band).transpose());
    let (d, s, h, u, v) = (d?, s?, h?, u?, v?);
    if !q.qualified { return Ok(empty("unqualified")); }
    let (Some(d), Some(s), Some(h), Some(u), Some(v)) = (d, s, h, u, v)
        else { return Ok(empty("missing_independent_bounds")); };

    let levels = levels(&raw, &d, &s, &h);
    if levels.is_empty() { return Ok(empty("incompatible_raw_reference")); }
    // (u,v) = (H0,H1) − (P,Q). The Minkowski sum with the independent
    // high-read rectangle has facet normals from the two summands: only
    // horizontal, vertical and the two diagonals. So sharp support in these
    // four directions describes the entire polygon, not just its marginals.
    // Compute support on the *actual* level polygon, not its input strips,
    // whose supplied endpoints may be redundant or unattainable.
    let pu = meet(diff(&raw[1], &support(&levels, |p| p[0].clone())), &u);
    let pv = meet(diff(&raw[3], &support(&levels, |p| p[1].clone())), &v);
    let plus = diff(&sum(&raw[1], &raw[3]), &support(&levels, |p| p[0].add(&p[1])));
    let minus = diff(&diff(&raw[1], &raw[3]), &support(&levels, |p| p[0].sub(&p[1])));
    let domain = strip(&strip(&rectangle(&pu, &pv), 1, 1, &plus), 1, -1, &minus);
    if domain.is_empty() { return Ok(empty("incompatible_raw_reference")); }
    Ok(SwappedCalibration { status: "calibrated", domain,
        frozen: Some(Frozen {raw, d, s, h, u, v, levels}) })
}

impl SwappedCalibration {
    pub fn status(&self) -> &'static str { self.status }
    /// Joint closed polygon in (pre,post) offset order; may be a segment or point.
    pub fn vertices_cf(&self) -> Vec<ExactPair> {
        self.bias_domain().iter().map(|p| [cf(&p[0]), cf(&p[1])]).collect()
    }
    pub(crate) fn bias_domain(&self) -> &[Pair] { &self.domain }

    fn endpoints(&self) -> Option<[&Pair; 2]> {
        let jump = |p: &Pair| p[1].sub(&p[0]);
        let a = self.domain.iter().min_by_key(|p| jump(p))?;
        let b = self.domain.iter().max_by_key(|p| jump(p))?;
        Some([a, b])
    }
    /// Inclusive signed post minus pre. For a nonempty polygon every
    /// intermediate jump is also attainable by convexity.
    pub fn post_minus_pre_cf(&self) -> Option<ExactPair> {
        Some(self.endpoints()?.map(|p| cf(&p[1].sub(&p[0]))))
    }

    /// Full exact witness for a joint bias pair, not just membership in its
    /// separate coordinate bands. Order: u,v,x,d,s,h,L0,H0,L1,H1.
    pub(crate) fn witness_exact_at(&self, pair: &Pair) -> Option<Vec<Rat>> {
        let f = self.frozen.as_ref()?;
        let [u, v] = pair;
        if u < &f.u[0] || u > &f.u[1] || v < &f.v[0] || v > &f.v[1] { return None; }
        let p_band = diff(&f.raw[1], &point(u));
        let q_band = diff(&f.raw[3], &point(v));
        let feasible = strip(&strip(&f.levels, 1, 0, &p_band), 0, 1, &q_band);
        let [p, q] = feasible.first()?;
        let total = p.add(q);
        let x = meet(meet(meet(f.raw[0].clone(), &diff(&point(p), &f.d)),
                          &diff(&point(q), &f.s)),
                     &diff(&point(&total), &diff(&f.raw[2], &f.h)));
        debug_assert!(x[0] <= x[1]);
        let x = &x[0];
        let d = p.sub(x);
        let s = q.sub(x);
        let nominal = total.sub(x);
        let h = meet(f.h.clone(), &diff(&f.raw[2], &point(&nominal)));
        debug_assert!(h[0] <= h[1]);
        let h = &h[0];
        Some(vec![u.clone(), v.clone(), x.clone(), d, s, h.clone(),
                  x.clone(), p.add(u), nominal.add(h), q.add(v)])
    }

    pub fn witness_at_cf(&self, pair_v: [f64; 2]) -> Result<Option<Vec<Exact>>, String> {
        if !pair_v.iter().all(|x| x.is_finite()) { return Err("bias pair must be finite".into()); }
        Ok(self.witness_exact_at(&pair_v.map(Rat::from_f64)).map(|v| v.iter().map(cf).collect()))
    }

    /// Directed neighboring binary64 values for each exact jump endpoint;
    /// an unrepresentable outward neighbor is None, not an unbounded feasible set.
    pub fn post_minus_pre_brackets(&self) -> Option<[[Option<f64>; 2]; 2]> {
        Some(self.endpoints()?.map(|p| p[1].sub(&p[0]).bracket()))
    }

    pub fn endpoint_witnesses_cf(&self) -> Option<[Vec<Exact>; 2]> {
        Some(self.endpoints()?.map(|p| self.witness_exact_at(p)
            .expect("every projected vertex has a raw reference witness").iter().map(cf).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sym(r: f64) -> Option<[f64; 2]> { Some([-r, r]) }
    fn fixture(a: f64, h: f64, e: f64) -> SwappedReference {
        SwappedReference {
            raw_v: [0., 0., 1./16., 1./16.].map(|x| [x-e, x+e]),
            pre_shape_v: sym(1./8.), baseline_drift_v: sym(a), shape_drift_v: sym(h),
            pre_zero_v: sym(1./8.), post_zero_v: sym(1./8.), qualified: true,
        }
    }
    fn rational(a: f64) -> Rat { Rat::from_f64(a) }
    fn check_one(q: &SwappedReference, w: &[Rat]) {
        assert_eq!(w.len(), 10);
        let (u,v,x,d,s,h) = (&w[0],&w[1],&w[2],&w[3],&w[4],&w[5]);
        assert_eq!(&w[6..], &[x.clone(), x.add(d).add(u), x.add(d).add(s).add(h), x.add(s).add(v)]);
        for (k, bound) in [q.pre_zero_v, q.post_zero_v, None, q.pre_shape_v, q.baseline_drift_v, q.shape_drift_v]
            .into_iter().chain(q.raw_v.into_iter().map(Some)).enumerate() {
            if let Some([lo,hi]) = bound {
                assert!(w[k] >= rational(lo) && w[k] <= rational(hi));
            }
        }
    }

    #[test]
    fn same_zero_cross_range_differences_do_not_imply_zero_jump() {
        let q = fixture(1./64., 1./32., 1./1024.);
        let fit = calibrate_swapped_reference(&q).unwrap();
        assert_eq!(fit.post_minus_pre_cf(),Some([15./256.,49./256.].map(|v|cf(&rational(v)))));
        let [lo,hi] = fit.endpoints().unwrap();
        for p in [lo,hi] { check_one(&q, &fit.witness_exact_at(p).unwrap()); }
        assert!(fit.endpoint_witnesses_cf().is_some());
        assert!(fit.witness_at_cf([0.,0.]).unwrap().is_none());
    }

    #[test]
    fn broad_prior_admits_distinct_worlds_on_the_same_exact_raws() {
        let q = fixture(1./16., 0., 0.);
        let fit = calibrate_swapped_reference(&q).unwrap();
        assert_eq!(fit.post_minus_pre_cf(),Some([0.,0.25].map(|v|cf(&rational(v)))));
        for x in [[0.,0.],[-0.125,0.125],[-0.0625,0.0625]] {
            check_one(&q, &fit.witness_exact_at(&x.map(rational)).unwrap());
        }
        let mut reversed=q;
        reversed.raw_v=q.raw_v.map(|[lo,hi]|[-hi,-lo]);
        assert_eq!(calibrate_swapped_reference(&reversed).unwrap().post_minus_pre_cf(),
                   Some([-0.25,0.].map(|v|cf(&rational(v)))));
    }

    #[test]
    fn joint_support_cannot_be_replaced_with_two_marginals_and_a_jump_band() {
        let mut q = fixture(1., 0., 0.);
        q.raw_v=[[0.;2];4]; q.pre_shape_v=sym(1.); q.pre_zero_v=sym(1.); q.post_zero_v=sym(1.);
        let fit=calibrate_swapped_reference(&q).unwrap();
        assert_eq!(fit.vertices_cf(),vec![[-1.,1.],[1.,-1.]].into_iter()
            .map(|p|p.map(|x|cf(&rational(x)))).collect::<Vec<_>>());
        assert!(fit.witness_at_cf([1.,1.]).unwrap().is_none());
        assert!(fit.witness_at_cf([0.,0.]).unwrap().is_some());
        assert!(fit.witness_at_cf([0.,f64::from_bits(1)]).unwrap().is_none());
    }

    #[test]
    fn qualified_contradiction_is_distinct_from_unqualified_or_missing_bounds() {
        let mut q=fixture(0.,0.,0.);
        q.pre_shape_v=sym(0.); q.pre_zero_v=sym(0.); q.post_zero_v=sym(0.);
        assert_eq!(calibrate_swapped_reference(&q).unwrap().status(),"incompatible_raw_reference");
        q.qualified=false;
        assert_eq!(calibrate_swapped_reference(&q).unwrap().status(),"unqualified");
        q.qualified=true; q.baseline_drift_v=None;
        assert_eq!(calibrate_swapped_reference(&q).unwrap().status(),"missing_independent_bounds");
        q.pre_zero_v=Some([2.,1.]); q.qualified=false;
        assert!(calibrate_swapped_reference(&q).is_err());
        q.raw_v[2]=[f64::NAN;2]; assert!(calibrate_swapped_reference(&q).is_err());
    }

    #[test]
    fn extreme_common_mode_reconstructs_without_binary64_overflow() {
        let mut q=fixture(0.,0.,0.);
        q.raw_v=[[f64::MAX;2];4];
        q.pre_zero_v=sym(0.);q.post_zero_v=sym(0.);q.pre_shape_v=sym(0.);
        let fit=calibrate_swapped_reference(&q).unwrap();
        let z=rational(0.); assert_eq!(fit.bias_domain(),&[point(&z)]);
        check_one(&q,&fit.witness_exact_at(&point(&z)).unwrap());
        assert!(fit.witness_at_cf([f64::INFINITY,0.]).is_err());
    }

    #[test]
    fn forward_generated_corners_recover_the_raws_at_every_reported_bias_vertex() {
        for k in 0..32 {
            let z=|bit| if k & (1i32<<bit) == 0i32 { -1.0 } else { 1.0 };
            let (x,d,s,h,u,v)=(5./32.,z(0)/8.,z(1)/16.,z(2)/32.,z(3)/8.,z(4)/8.);
            let raw=[x,x+d+u,x+d+s+h,x+s+v];
            let mut q=fixture(1./16.,1./32.,0.);
            q.raw_v=std::array::from_fn(|i| [raw[i]-(i as f64)/128., raw[i]+1./64.]);
            let fit=calibrate_swapped_reference(&q).unwrap();
            assert_eq!(fit.status(),"calibrated");
            check_one(&q,&fit.witness_exact_at(&[rational(u),rational(v)]).unwrap());
            for p in fit.bias_domain() {check_one(&q,&fit.witness_exact_at(p).unwrap());}
        }
    }
}
