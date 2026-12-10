//! Sharp transfer of independently measured range-zero bands to two point epochs.
//!
//! This model is one scalar zero `z(t)` on one calibrated clock. Each anchor
//! bounds its value at a known instant. An independently supplied nonnegative
//! rate `L` bounds `|z(t)-z(s)| <= L |t-s|` throughout the relevant span.
//! Neither equal calibration endpoints nor a good fit establishes that rate.
//! A missing rate is not zero. An ADC aperture average is not a point value at
//! its midpoint. In particular this does not justify a common zero across all
//! acquisitions assigned to an epoch; that operator requires its own evidence.
//!
//! For interval anchors `[a_i,b_i]`, the lower envelope is
//! `max_i(a_i-L|t-t_i|)`, the upper is `min_i(b_i+L|t-t_i|)`. If the anchor
//! system is feasible, these are themselves feasible Lipschitz trajectories.
//! At two query times the exact joint support is their marginal box intersected
//! with `|v-u| <= L|t_post-t_pre|`: each included pair is extendible by adding
//! its two point constraints to the lower envelope. This module returns tight
//! closed bounds on `u,v,v-u` and constructive extremizers. Interpolation
//! between witness knots (constant outside them) gives a full attaining path;
//! it is not a reconstruction of the instrument's actual path.

use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

type Band = [Rat; 2];

/// A closed band for a directly calibrated point zero, not a held prediction.
#[derive(Clone, Copy, Debug)]
pub struct TimeAnchor {
    pub time: f64,
    pub zero_v: [f64; 2],
}

#[derive(Clone, Debug)]
struct Node {
    time: Rat,
    band: Band,
}

#[derive(Clone, Debug)]
struct Support {
    nodes: Vec<Node>,
    times: [Rat; 2],
    rate: Rat,
    bounds: [Band; 3],
}

/// An issued conditional support, or a reason no support could be issued.
#[derive(Clone, Debug)]
pub struct TimeTransfer {
    status: &'static str,
    support: Option<Support>,
}

fn stop(status: &'static str) -> TimeTransfer {
    TimeTransfer { status, support: None }
}

fn distance(a: &Rat, b: &Rat, rate: &Rat) -> Rat {
    if a >= b { a.sub(b) } else { b.sub(a) }.mul(rate)
}

fn intersect(dest: &mut Band, lo: Rat, hi: Rat) -> bool {
    if lo > dest[0] { dest[0] = lo; }
    if hi < dest[1] { dest[1] = hi; }
    dest[0] <= dest[1]
}

fn propagate(to: &mut Node, from: &Node, rate: &Rat) -> bool {
    let radius = distance(&to.time, &from.time, rate);
    intersect(&mut to.band, from.band[0].sub(&radius), from.band[1].add(&radius))
}

fn envelope_at(nodes: &[Node], time: &Rat, rate: &Rat) -> Band {
    // Each translated band contains z(time); the intersection is sharp.
    let mut bands = nodes.iter().map(|node| {
        let d = distance(&node.time, time, rate);
        [node.band[0].sub(&d), node.band[1].add(&d)]
    });
    let mut out = bands.next().expect("issued support has at least one anchor");
    for [lo, hi] in bands {
        let ok = intersect(&mut out, lo, hi);
        debug_assert!(ok);
    }
    out
}

/// Transport already qualified point-zero calibration data to independently
/// fixed `[pre, post]` times in the same units. Up to 64 anchor observations,
/// with unordered, repeated and negative times supported. Repeated instants
/// refer to the same value. The time order of pre and post does not fix the
/// sign of the reported difference (always post minus pre).
pub fn issue_time_transfer(
    anchors: &[TimeAnchor], target_times: [f64; 2], rate_v_per_time: Option<f64>, qualified: bool,
) -> Result<TimeTransfer, String> {
    if anchors.len() > 64 || target_times.iter().any(|x| !x.is_finite())
        || anchors.iter().any(|a| !a.time.is_finite() || !a.zero_v[0].is_finite()
            || !a.zero_v[1].is_finite() || a.zero_v[0] > a.zero_v[1])
        || rate_v_per_time.map_or(false, |v| !v.is_finite() || v < 0.0) {
        return Err("expected <=64 ordered finite point bands, finite times and a finite nonnegative optional rate".into());
    }
    if !qualified { return Ok(stop("unqualified_time_transfer")); }
    let Some(rate) = rate_v_per_time else { return Ok(stop("missing_drift_rate")); };
    if anchors.is_empty() { return Ok(stop("missing_time_anchors")); }
    let rate = Rat::from_f64(rate);
    let times = target_times.map(Rat::from_f64);
    let mut input: Vec<_> = anchors.iter().map(|a| Node {
        time: Rat::from_f64(a.time), band: a.zero_v.map(Rat::from_f64),
    }).collect();
    input.sort_by(|a,b| a.time.cmp(&b.time));
    let mut nodes = Vec::<Node>::with_capacity(input.len());
    for node in input {
        if let Some(last) = nodes.last_mut() {
            if last.time == node.time {
                let [lo, hi] = node.band;
                if !intersect(&mut last.band, lo, hi) { return Ok(stop("incompatible_time_anchors")); }
                continue;
            }
        }
        nodes.push(node);
    }

    // In one dimension adjacent increment bounds imply all pairwise bounds.
    // A forward pass projects prefix bands; the reverse pass intersects the
    // suffix information, giving each node its exact feasible interval.
    for i in 1..nodes.len() {
        let (left, right) = nodes.split_at_mut(i);
        if !propagate(&mut right[0], &left[i-1], &rate) { return Ok(stop("incompatible_time_anchors")); }
    }
    for i in (1..nodes.len()).rev() {
        let (left, right) = nodes.split_at_mut(i);
        if !propagate(&mut left[i-1], &right[0], &rate) { return Ok(stop("incompatible_time_anchors")); }
    }
    let us = envelope_at(&nodes, &times[0], &rate);
    let vs = envelope_at(&nodes, &times[1], &rate);
    let d = distance(&times[0], &times[1], &rate);
    let jumps = [vs[0].sub(&us[1]).max(Rat::from_i64(0).sub(&d)), vs[1].sub(&us[0]).min(d)];
    debug_assert!(jumps[0] <= jumps[1]);
    Ok(TimeTransfer {
        status: "issued",
        support: Some(Support { nodes, times, rate, bounds: [us, vs, jumps] }),
    })
}

impl TimeTransfer {
    pub fn status(&self) -> &'static str { self.status }

    /// Sharp closed bounds in this order: [pre, post, signed post-minus-pre].
    /// The three strips together characterize the projection, not a Cartesian
    /// box on three independently adjustable variables.
    pub fn bounds_cf(&self) -> Option<[[Exact; 2]; 3]> {
        let b = self.bounds_exact()?;
        Some(std::array::from_fn(|i| [cf(&b[i][0]), cf(&b[i][1])]))
    }

    /// Preserve exact values for downstream predictors. A product of two
    /// binary64 values (time displacement and rate) need not fit in binary64.
    pub(crate) fn bounds_exact(&self) -> Option<&[Band; 3]> {
        self.support.as_ref().map(|s| &s.bounds)
    }

    pub(crate) fn witness_exact(&self, pre: &Rat, post: &Rat) -> Option<Vec<[Rat; 2]>> {
        let s = self.support.as_ref()?;
        let jump = post.sub(pre);
        for (x,b) in [pre, post, &jump].iter().zip(&s.bounds) {
            if *x < &b[0] || *x > &b[1] { return None; }
        }
        // Lower feasible extension after fixing the two queried values.
        // Base lower envelope is already evaluated at the anchor nodes.
        let mut knots: Vec<_> = s.nodes.iter().map(|node| {
            let a = pre.sub(&distance(&node.time, &s.times[0], &s.rate));
            let b = post.sub(&distance(&node.time, &s.times[1], &s.rate));
            [node.time.clone(), node.band[0].clone().max(a).max(b)]
        }).collect();
        knots.extend([[s.times[0].clone(), pre.clone()], [s.times[1].clone(), post.clone()]]);
        knots.sort_by(|a,b| a[0].cmp(&b[0]));
        // Coincident timed constraints all concern one value. Exact membership
        // above makes their lower-envelope values agree, including at ±0.0.
        knots.dedup();
        Some(knots)
    }

    /// Concrete piecewise-linear path attaining a proposed point pair, or
    /// None if unissued or incompatible. The coordinates are exact signed
    /// continued fractions for [time, zero] in chronological unique order.
    pub fn witness_cf(&self, pre: f64, post: f64) -> Result<Option<Vec<[Exact; 2]>>, String> {
        if !pre.is_finite() || !post.is_finite() {
            return Err("expected two finite point zeros".into());
        }
        Ok(self.witness_exact(&Rat::from_f64(pre), &Rat::from_f64(post)).map(curve_cf))
    }

    /// Construct both fully attaining paths, in [minimum, maximum]
    /// post-minus-pre order, even if an extremum is not binary64-representable.
    pub fn delta_witnesses_cf(&self) -> Option<[Vec<[Exact; 2]>; 2]> {
        let [us, vs, jumps] = self.bounds_exact()?;
        Some(std::array::from_fn(|i| {
            let d = &jumps[i];
            let u = us[0].clone().max(vs[0].sub(d));
            let v = u.add(d);
            curve_cf(self.witness_exact(&u,&v).expect("closed feasible difference extremum"))
        }))
    }
}

fn curve_cf(knots: Vec<[Rat;2]>) -> Vec<[Exact;2]> {
    knots.into_iter().map(|[t,v]| [cf(&t),cf(&v)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(time:f64, lo:f64, hi:f64) -> TimeAnchor { TimeAnchor {time,zero_v:[lo,hi]} }
    fn ints(x: [[i64;2];3]) -> [Band;3] { x.map(|b| b.map(Rat::from_i64)) }
    fn f(x:f64) -> Rat { Rat::from_f64(x) }

    fn check_curve(data: &[TimeAnchor], times: [f64;2], rate:f64,
        pair: [&Rat;2], curve:&[[Rat;2]]) {
        for w in curve.windows(2) {
            assert!(w[0][0]<w[1][0],"duplicate or unsorted knot");
            let dd=distance(&w[0][0],&w[1][0],&f(rate));
            let dv=w[1][1].sub(&w[0][1]);
            assert!(dv<=dd && dv>=f(0.).sub(&dd));
        }
        let at=|t| &curve.iter().find(|[x,_]|x==&f(t)).unwrap()[1];
        for anchor in data {
            assert!(at(anchor.time)>=&f(anchor.zero_v[0]) && at(anchor.time)<=&f(anchor.zero_v[1]));
        }
        for i in 0..2 { assert_eq!(at(times[i]),pair[i]); }
    }

    #[test]
    fn agreeing_endpoints_allow_a_real_transient_but_not_independent_extremes() {
        let data=[a(0.,0.,0.),a(2.,0.,0.)];
        let times=[0.5,1.25];
        let out=issue_time_transfer(&data,times,Some(1.),true).unwrap();
        let b=out.bounds_exact().unwrap();
        assert_eq!(b,&[[-0.5,0.5],[-0.75,0.75],[-0.75,0.75]].map(|band|band.map(f)));
        assert!(out.witness_cf(-0.5,0.75).unwrap().is_none());
        for (u,v) in [(-0.5,0.25),(0.5,-0.25),(0.,0.),(0.,0.75)] {
            let (pu,pv)=(f(u),f(v));
            check_curve(&data,times,1.,[&pu,&pv],&out.witness_exact(&pu,&pv).unwrap());
        }
        for (i,curve) in out.delta_witnesses_cf().unwrap().iter().enumerate() {
            assert_eq!(curve.len(),4);
            assert_eq!(curve[1][0],cf(&f(times[0])));
            assert_eq!(curve[2][0],cf(&f(times[1])));
            let u=b[0][0].clone().max(b[1][0].sub(&b[2][i]));
            assert_eq!(curve[1][1],cf(&u));
            assert_eq!(curve[2][1],cf(&u.add(&b[2][i])));
        }
    }

    #[test]
    fn same_instant_intersects_bands_zero_rate_is_not_missing_and_order_is_signed() {
        let data=[a(5.,4.,5.),a(-0.,0.,1.),a(0.,1.,3.),a(2.,-5.,20.)];
        let out=issue_time_transfer(&data,[5.,0.],Some(1.),true).unwrap();
        assert_eq!(out.bounds_exact(),Some(&ints([[4,5],[1,1],[-4,-3]])));
        let curve=out.witness_exact(&f(5.),&f(1.)).unwrap();
        check_curve(&data,[5.,0.],1.,[&f(5.),&f(1.)],&curve);
        assert_eq!(curve.len(),3);
        let out=issue_time_transfer(&data,[2.,2.],Some(1.),true).unwrap();
        assert_eq!(out.bounds_exact(),Some(&ints([[1,3],[1,3],[0,0]])));
        assert!(out.witness_cf(1.,3.).unwrap().is_none());
        let common=[a(-2.,-1.,2.),a(2.,1.,4.)];
        let out=issue_time_transfer(&common,[-9.,8.],Some(0.),true).unwrap();
        assert_eq!(out.bounds_exact(),Some(&ints([[1,2],[1,2],[0,0]])));
        assert_eq!(issue_time_transfer(&common,[-9.,8.],None,true).unwrap().status(),"missing_drift_rate");
    }

    #[test]
    fn nonadjacent_distant_anchors_also_constrain_extrapolations() {
        // The middle broad anchor alone could hide both the inconsistency
        // and the forced unit slope between the other two.
        let bad=[a(3.,-90.,90.),a(8.,9.,10.),a(0.,0.,0.)];
        let out=issue_time_transfer(&bad,[1.,4.],Some(1.),true).unwrap();
        assert_eq!(out.status(),"incompatible_time_anchors");
        assert!(out.delta_witnesses_cf().is_none());
        let good=[a(3.,-90.,90.),a(8.,8.,8.),a(-0.,0.,0.)];
        let out=issue_time_transfer(&good,[-1.,9.],Some(1.),true).unwrap();
        assert_eq!(out.bounds_exact(),Some(&ints([[-1,1],[7,9],[6,10]])));
        let flat=[a(-0.,0.,0.),a(0.,1.,1.)];
        assert_eq!(issue_time_transfer(&flat,[0.,1.],Some(f64::MAX),true).unwrap().status(),
            "incompatible_time_anchors");
    }

    #[test]
    fn fractional_product_does_not_round_before_membership_or_witness() {
        let p=f64::from_bits(1f64.to_bits()+1);
        let rounded=p*p;
        let next=f64::from_bits(rounded.to_bits()+1);
        let data=[a(0.,0.,0.)];
        let out=issue_time_transfer(&data,[0.,p],Some(p),true).unwrap();
        let exact=f(p).mul(&f(p));
        assert_eq!(exact.bracket(),[Some(rounded),Some(next)]);
        assert_eq!(out.bounds_exact().unwrap()[2][1],exact);
        assert!(out.witness_cf(0.,rounded).unwrap().is_some());
        assert!(out.witness_cf(0.,next).unwrap().is_none());
        assert_eq!(out.delta_witnesses_cf().unwrap()[1].last().unwrap()[1],cf(&exact));
        let tiny=f64::from_bits(1);
        let out=issue_time_transfer(&data,[0.,tiny],Some(tiny),true).unwrap();
        let width=&out.bounds_exact().unwrap()[2][1];
        assert!(width>&f(0.) && width<&f(tiny));
        assert_eq!(width.bracket(),[Some(0.),Some(tiny)]);
        assert!(out.witness_cf(0.,tiny).unwrap().is_none());
    }

    #[test]
    fn cap_and_finiteness_are_checked_even_when_unqualified() {
        assert!(issue_time_transfer(&[a(0.,0.,1.);65],[0.,1.],None,false).is_err());
        assert!(issue_time_transfer(&[a(0.,0.,1.);64],[0.,1.],Some(1.),true).is_ok());
        for x in [f64::NEG_INFINITY,f64::INFINITY,f64::NAN] {
            assert!(issue_time_transfer(&[a(x,0.,1.)],[0.,1.],None,false).is_err());
            assert!(issue_time_transfer(&[a(0.,x,1.)],[0.,1.],None,false).is_err());
            assert!(issue_time_transfer(&[a(0.,0.,x)],[0.,1.],None,false).is_err());
            assert!(issue_time_transfer(&[],[0.,x],Some(1.),false).is_err());
            assert!(issue_time_transfer(&[],[0.,1.],Some(x),false).is_err());
        }
        assert!(issue_time_transfer(&[],[0.,1.],Some(-1.),true).is_err());
        assert!(issue_time_transfer(&[a(0.,1.,0.)],[0.,1.],None,false).is_err());
        assert_eq!(issue_time_transfer(&[],[0.,1.],Some(0.),true).unwrap().status(),"missing_time_anchors");
        let unq=issue_time_transfer(&[a(0.,0.,0.)],[0.,1.],Some(1.),false).unwrap();
        assert_eq!(unq.status(),"unqualified_time_transfer");
        assert!(unq.bounds_cf().is_none() && unq.witness_cf(0.,0.).unwrap().is_none());
        assert!(unq.witness_cf(0.,f64::NAN).is_err());
    }

    #[test]
    fn exhaustive_integer_trajectories_validate_endpoints_and_joint_witnesses() {
        // Independent finite oracle: enumerate the path itself, not cones or
        // propagation. Integer times/rate/bands give an integral difference
        // polytope, also after fixing an integer pair.
        let catalog=[[-2,-2],[-2,0],[-1,1],[0,2],[2,2]];
        for first in catalog { for middle in catalog { for last in catalog {
            let data=[a(4.,last[0] as f64,last[1] as f64),
                      a(0.,first[0] as f64,first[1] as f64),
                      a(2.,middle[0] as f64,middle[1] as f64)];
            let mut truth=std::collections::BTreeSet::new();
            for t0 in first[0]..=first[1] {for t1 in t0-1..=t0+1 {
                for t2 in (t1-1).max(middle[0])..=(t1+1).min(middle[1]) {for t3 in t2-1..=t2+1 {
                    if (t3-1).max(last[0]) <= (t3+1).min(last[1]) {truth.insert((t1,t3));}
                }}
            }}
            let out=issue_time_transfer(&data,[1.,3.],Some(1.),true).unwrap();
            if truth.is_empty() {
                assert_eq!(out.status(),"incompatible_time_anchors");
                continue;
            }
            let minmax=|select:fn(i64,i64)->i64| {
                let vals=truth.iter().map(|&(u,v)|select(u,v));
                [vals.clone().min().unwrap(),vals.max().unwrap()]
            };
            assert_eq!(out.bounds_exact().unwrap(),&ints([minmax(|u,_|u),minmax(|_,v|v),minmax(|u,v|v-u)]));
            for u in -3..=3 { for v in -3..=3 {
                let pu=Rat::from_i64(u); let pv=Rat::from_i64(v);
                let path=out.witness_exact(&pu,&pv);
                assert_eq!(path.is_some(),truth.contains(&(u,v)));
                if let Some(path)=path {check_curve(&data,[1.,3.],1.,[&pu,&pv],&path);}
            }}
        }}}
    }
}
