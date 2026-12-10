//! Condition all available point references once, then forecast on a causal suffix.
//!
//! For one scalar rate-bounded offset, time separates past and future. Let t*
//! be the last *event time* among the admitted calibration roles and anchors.
//! First condition the original four-raw domain (including its sum face),
//! all anchor bands and the rate jointly, then project onto z(t*) in [l,h].
//! Conversely, every z in [l,h] has a prefix witness: the linear constraints
//! are convex and closed. A future path can be joined to any matching prefix;
//! consecutive slope bounds suffice on a line. Thus two future point values
//! have a parallelogram in (earlier value, later-minus-earlier) coordinates.
//! A late reference may sharpen a retrospective replay; it cannot be used as
//! a live input. The caller must establish availability by issue time on the
//! same clock. Event chronology alone does not establish that fact. Finite
//! apertures cannot be substituted by their midpoints.

use crate::{
    iv_bridge_time_transfer::TimeAnchor,
    iv_forest_rational::Rat,
    iv_joint_raw_time_bridge::{issue_joint_raw_time_bridge, JointRawTimeBridge, JointRawTimeWitness},
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_swapped_reference::SwappedCalibration,
};
use std::sync::Arc;

type Pair = [Rat; 2];

#[derive(Clone, Debug)]
struct Prefix {
    last: f64,
    time: Rat,
    band: Pair,
    rate: Rat,
    history: JointRawTimeBridge,
}

/// Exact sufficient state for future forecasts, with the original fit retained
/// for constructing a witness only. Repeated forecasts do not refit the data.
#[derive(Clone, Debug)]
pub struct CausalLastAnchor {
    status: &'static str,
    prefix: Option<Arc<Prefix>>,
}

#[derive(Clone, Debug)]
struct Future {
    prefix: Arc<Prefix>,
    times: Pair,
    early: usize,
    early_reach: Rat,
    step: Rat,
    polygon: Vec<Pair>,
}

/// A prior-only forecast and exact pair of future role times, in caller order.
#[derive(Clone, Debug)]
pub struct CausalLastForecast {
    status: &'static str,
    future: Option<Future>,
}

/// Full, single-trajectory certificate; all four raw reads belong to the same
/// prefix and the suffix starts at the same boundary value.
#[derive(Clone, Debug)]
pub struct CausalPathWitness {
    original: JointRawTimeWitness,
    suffix: Vec<Pair>,
}

impl CausalPathWitness {
    /// u,v,x,d,s,h and the corresponding L0,H0,L1,H1 (same order as v3).
    pub fn raw_cf(&self) -> Vec<Exact> { self.original.raw_cf() }

    /// Chronological unique [time,offset] knots, including the boundary.
    /// Linear interpolation between knots attains the stated model.
    pub fn path_cf(&self) -> Vec<[Exact; 2]> {
        let mut path = self.original.path_cf();
        path.extend(self.suffix.iter().map(|p| [cf(&p[0]), cf(&p[1])]));
        path
    }
}

fn f(x: f64) -> Rat { Rat::from_f64(x) }

/// Accept only caller-admitted, point-valued references known by issue time.
/// Calibration field validation and qualification are the same as the v3
/// joint raw bridge. Raw offset roles may be reversed or coincident. The
/// latest event may be a separate anchor rather than a raw-calibration role.
pub fn condition_last_anchor(
    raw: &SwappedCalibration,
    calibration_times: [f64; 2],
    anchors: &[TimeAnchor],
    rate_v_per_time: Option<f64>,
    qualified: bool,
) -> Result<CausalLastAnchor, String> {
    let last = anchors.iter().map(|a| a.time)
        .fold(calibration_times[0].max(calibration_times[1]), f64::max);
    // Coincident target roles require one boundary value. This solve retains
    // every directed constraint on the original raw-calibration polygon.
    let history = issue_joint_raw_time_bridge(raw, calibration_times, [last; 2],
                                             anchors, rate_v_per_time, qualified)?;
    let Some(bands) = history.bounds_exact() else {
        return Ok(CausalLastAnchor { status: history.status(), prefix: None });
    };
    let state = Prefix {
        last, time: f(last), band: bands[0].clone(),
        rate: f(rate_v_per_time.expect("issued fit requires a rate")), history,
    };
    Ok(CausalLastAnchor { status: "issued", prefix: Some(Arc::new(state)) })
}

fn exact_pair(p: &Pair) -> [Exact; 2] { [cf(&p[0]), cf(&p[1])] }

impl CausalLastAnchor {
    pub fn status(&self) -> &'static str { self.status }

    pub fn last_time(&self) -> Option<f64> { Some(self.prefix.as_ref()?.last) }

    /// Attained closed range at the latest event, not that event's input band.
    pub fn last_band_cf(&self) -> Option<[Exact; 2]> {
        Some(exact_pair(&self.prefix.as_ref()?.band))
    }

    /// The number of exact operations is independent of prefix length.
    /// A target at the boundary is allowed. A target earlier than the
    /// boundary returns no support: the past-times smoothing problem must
    /// not be silently evaluated by a one-way forecast.
    pub fn forecast(&self, target_times: [f64; 2]) -> Result<CausalLastForecast, String> {
        if !target_times.iter().all(|t| t.is_finite()) {
            return Err("two finite point target times required".into());
        }
        let stop = |status| Ok(CausalLastForecast { status, future: None });
        let Some(prefix) = &self.prefix else { return stop(self.status); };
        if target_times.iter().any(|t| *t < prefix.last) {
            return stop("target_precedes_conditioned_prefix");
        }
        let times = target_times.map(f);
        let early = usize::from(times[1] < times[0]);
        let early_reach = times[early].sub(&prefix.time).mul(&prefix.rate);
        let step = times[1 - early].sub(&times[early]).mul(&prefix.rate);
        let lo = prefix.band[0].sub(&early_reach);
        let hi = prefix.band[1].add(&early_reach);
        // Parallelogram (or segment or singleton) in role order. Each
        // vertex is attained: choose its earlier value then an extreme step.
        let mut polygon = if early == 0 {
            vec![[lo.clone(), lo.sub(&step)], [hi.clone(), hi.sub(&step)],
                 [hi.clone(), hi.add(&step)], [lo.clone(), lo.add(&step)]]
        } else {
            vec![[lo.sub(&step), lo.clone()], [lo.add(&step), lo.clone()],
                 [hi.add(&step), hi.clone()], [hi.sub(&step), hi.clone()]]
        };
        polygon.dedup();
        if polygon.len() > 1 && polygon.first() == polygon.last() { polygon.pop(); }
        Ok(CausalLastForecast {
            status: "issued",
            future: Some(Future { prefix: Arc::clone(prefix), times, early, early_reach, step, polygon }),
        })
    }
}

impl CausalLastForecast {
    pub fn status(&self) -> &'static str { self.status }

    pub fn vertices_cf(&self) -> Vec<[Exact; 2]> {
        self.future.as_ref().map_or_else(Vec::new, |s| s.polygon.iter().map(exact_pair).collect())
    }

    /// pre, post, post-minus-pre and sum in the same format as v3. The sum
    /// is tight but not an additional independent restriction on this suffix.
    pub fn bands_cf(&self) -> Option<[[Exact; 2]; 4]> {
        let s = self.future.as_ref()?;
        let gauge = |p: &Pair| [p[0].clone(), p[1].clone(), p[1].sub(&p[0]), p[0].add(&p[1])];
        let first = gauge(&s.polygon[0]);
        let mut bands = first.map(|v| [v.clone(), v]);
        for vertex in s.polygon.iter().skip(1) {
            for (b, v) in bands.iter_mut().zip(gauge(vertex)) {
                if v < b[0] { b[0] = v.clone(); }
                if v > b[1] { b[1] = v; }
            }
        }
        Some(std::array::from_fn(|i| exact_pair(&bands[i])))
    }

    fn witness_exact(&self, pair: &Pair) -> Option<CausalPathWitness> {
        let s = self.future.as_ref()?;
        let (ei, li) = (s.early, 1 - s.early);
        let (early, late) = (&pair[ei], &pair[li]);
        if late > &early.add(&s.step) || late < &early.sub(&s.step) { return None; }
        let lo = s.prefix.band[0].clone().max(early.sub(&s.early_reach));
        let hi = s.prefix.band[1].clone().min(early.add(&s.early_reach));
        if lo > hi { return None; }
        // Suffix cannot depend on the particular pre-boundary path, but it
        // has to be joined to a prefix actually attaining this same lo.
        let original = s.prefix.history.witness_exact(&lo, &lo)?;
        let mut suffix = Vec::with_capacity(2);
        if s.times[ei] > s.prefix.time {
            suffix.push([s.times[ei].clone(), early.clone()]);
        }
        if s.times[li] > s.times[ei] {
            suffix.push([s.times[li].clone(), late.clone()]);
        }
        Some(CausalPathWitness { original, suffix })
    }

    pub fn witness_cf(&self, pre: f64, post: f64) -> Result<Option<CausalPathWitness>, String> {
        if !pre.is_finite() || !post.is_finite() {
            return Err("two finite proposed offsets required".into());
        }
        Ok(self.witness_exact(&[f(pre), f(post)]))
    }

    pub fn vertex_witnesses(&self) -> Vec<CausalPathWitness> {
        self.future.as_ref().map_or_else(Vec::new, |s| s.polygon.iter().map(|v| {
            self.witness_exact(v).expect("every closed suffix vertex must have a prefix witness")
        }).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_swapped_reference::{calibrate_swapped_reference, SwappedReference};
    use std::collections::BTreeSet;

    fn sym(x: f64) -> Option<[f64; 2]> { Some([-x,x]) }
    fn specimen() -> SwappedReference {
        SwappedReference { raw_v: [[0.;2];4], pre_shape_v: sym(1.),
            baseline_drift_v: sym(1.), shape_drift_v: sym(0.),
            pre_zero_v: sym(1.), post_zero_v: sym(1.), qualified: true }
    }
    fn a(time: f64, lo: f64, hi: f64) -> TimeAnchor { TimeAnchor {time, zero_v:[lo,hi]} }
    fn read_cf(x: &Exact) -> Rat {
        let (z, o) = (f(0.), f(1.));
        let value = x.1.iter().rev().map(|term| term.bytes().fold(z.clone(), |n,b| {
            assert!(b == b'0' || b == b'1');
            n.add(&n).add(if b == b'0' { &z } else { &o })
        })).reduce(|s, n| n.add(&o.div(&s))).unwrap();
        if x.0 { z.sub(&value) } else { value }
    }
    fn check_witness(q:&SwappedReference, cal:[f64;2], anchors:&[TimeAnchor], rate:f64,
                     times:[f64;2], values:&Pair, w:&CausalPathWitness) {
        let raw: Vec<_> = w.raw_cf().iter().map(read_cf).collect();
        assert_eq!(&raw[6..], &[raw[2].clone(),raw[2].add(&raw[3]).add(&raw[0]),
            raw[2].add(&raw[3]).add(&raw[4]).add(&raw[5]),raw[2].add(&raw[4]).add(&raw[1])]);
        let in_band = |x:&Rat,b:[f64;2]| f(b[0])<=*x && *x<=f(b[1]);
        for (x,b) in raw[6..].iter().zip(q.raw_v) { assert!(in_band(x,b)); }
        for (i,b) in [(0,q.pre_zero_v),(1,q.post_zero_v),(3,q.pre_shape_v),
                      (4,q.baseline_drift_v),(5,q.shape_drift_v)] {
            assert!(in_band(&raw[i],b.unwrap()));
        }
        let knots:Vec<_> = w.path_cf().iter().map(|p| [read_cf(&p[0]),read_cf(&p[1])]).collect();
        for p in knots.windows(2) {
            assert!(p[1][0]>p[0][0]);
            let reach=p[1][0].sub(&p[0][0]).mul(&f(rate));
            assert!(p[1][1]<=p[0][1].add(&reach) && p[1][1]>=p[0][1].sub(&reach));
        }
        let at=|t| &knots.iter().find(|p| p[0]==f(t)).unwrap()[1];
        for i in 0..2 { assert_eq!(at(cal[i]), &raw[i]); assert_eq!(at(times[i]), &values[i]); }
        for row in anchors { assert!(in_band(at(row.time),row.zero_v)); }
    }
    #[test]
    fn keep_joint_source_sum_before_last_anchor_not_as_a_new_future_facet() {
        let q=specimen();
        let raw=calibrate_swapped_reference(&q).unwrap();
        // u+v=0 from the raw reads; |u-v| <= 1/4 from time. Individually
        // both raw marginals originally reach +/-1, including v=1.
        let prefix=condition_last_anchor(&raw,[0.,1.],&[],Some(0.25),true).unwrap();
        assert_eq!(prefix.last_time(),Some(1.));
        assert_eq!(prefix.last_band_cf(),Some(exact_pair(&[-0.125,0.125].map(f))));
        let live=prefix.forecast([2.,3.]).unwrap();
        let expected=[[-0.375,0.375],[-0.625,0.625],[-0.25,0.25],[-1.,1.]];
        assert_eq!(live.bands_cf(),Some(expected.map(|p|exact_pair(&p.map(f)))));
        assert_eq!(live.vertices_cf().len(),4);
        // Dropping the source sum first would allow the constant path z=1.
        assert!(live.witness_cf(1.,1.).unwrap().is_none());
        assert!(live.witness_cf(-0.375,0.625).unwrap().is_none());
        let w=live.witness_cf(0.375,0.625).unwrap().unwrap();
        check_witness(&q,[0.,1.],&[],0.25,[2.,3.],&[f(0.375),f(0.625)],&w);
    }
    #[test]
    fn causal_suffix_equals_full_calibration_with_original_witnesses() {
        // Both role orders, latest external anchor, and simultaneous reads.
        let mut q=specimen();
        for noisy in [false,true] {
            if noisy {
                q.raw_v=[[-0.25,0.],[0.,0.25],[-0.125,0.125],[-0.25,0.25]];
                q.shape_drift_v=sym(0.0625);
            }
            let raw=calibrate_swapped_reference(&q).unwrap();
            for (cal,anchors) in [
                ([0.,1.],vec![]), ([1.,0.],vec![a(-1.,-0.125,0.25)]),
                ([1.,1.],vec![a(1.,-1.,0.25),a(0.5,-0.125,1.)]),
                ([0.,1.],vec![a(2.,-0.25,0.25),a(1.5,-0.5,0.5),a(2.,0.,1.)]),
            ] {
                for rate in [0.,0.125,0.5] {
                    let prefix=condition_last_anchor(&raw,cal,&anchors,Some(rate),true).unwrap();
                    let end=prefix.last_time().unwrap();
                    for offsets in [[0.,0.],[1.,1.],[0.,0.5],[1.,0.],[0.25,1.5],[1.5,0.25]] {
                        let times=offsets.map(|v|v+end);
                        let live=prefix.forecast(times).unwrap();
                        let full=issue_joint_raw_time_bridge(&raw,cal,times,&anchors,Some(rate),true).unwrap();
                        assert_eq!(live.bands_cf(),full.bands_cf());
                        let set=|p:Vec<[Exact;2]>|p.into_iter().collect::<BTreeSet<_>>();
                        assert_eq!(set(live.vertices_cf()),set(full.vertices_cf()));
                        for (pair,w) in live.future.as_ref().unwrap().polygon.iter().zip(live.vertex_witnesses()) {
                            check_witness(&q,cal,&anchors,rate,times,pair,&w);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn hold_on_noncausal_target_or_missing_rate_and_reject_bad_input() {
        let raw=calibrate_swapped_reference(&specimen()).unwrap();
        let anchors=[a(4.,-0.25,0.5)];
        let prefix=condition_last_anchor(&raw,[2.,1.],&anchors,Some(1.),true).unwrap();
        let out=prefix.forecast([3.,5.]).unwrap();
        assert_eq!(out.status(),"target_precedes_conditioned_prefix");
        assert!(out.bands_cf().is_none() && out.vertices_cf().is_empty());
        assert!(out.witness_cf(0.,0.).unwrap().is_none());
        assert!(out.witness_cf(f64::INFINITY,0.).is_err());
        assert_eq!(condition_last_anchor(&raw,[0.;2],&[],None,true).unwrap().forecast([1.,2.])
            .unwrap().status(),"missing_drift_rate");
        let held=condition_last_anchor(&raw,[0.;2],&[],None,false).unwrap();
        assert_eq!(held.status(),"unqualified_time_transfer");
        assert!(held.forecast([0.,f64::NAN]).is_err());
        assert!(condition_last_anchor(&raw,[0.,f64::NAN],&[],None,false).is_err());
        assert!(condition_last_anchor(&raw,[0.;2],&[a(0.,1.,0.)],None,false).is_err());
        let conflict=[a(0.,0.,0.),a(-0.,0.125,1.)];
        let incompatible=condition_last_anchor(&raw,[0.,1.],&conflict,Some(1.),true).unwrap();
        assert_eq!(incompatible.status(),"incompatible_time_anchors");
        assert!(incompatible.last_band_cf().is_none());
    }
    #[test]
    fn nonrepresentable_future_offset_does_not_round_away() {
        let mut q=specimen();
        q.pre_zero_v=sym(0.); q.post_zero_v=sym(0.);
        let raw=calibrate_swapped_reference(&q).unwrap();
        let dx=f64::from_bits(1);
        let prefix=condition_last_anchor(&raw,[0.;2],&[],Some(dx),true).unwrap();
        let out=prefix.forecast([dx+dx,dx]).unwrap();
        let r=f(dx).mul(&f(dx));
        assert_ne!(r,f(0.)); assert!(r<f(dx));
        assert_eq!(out.future.as_ref().unwrap().step,r);
        let pair=[r.add(&r),r];
        let w=out.witness_exact(&pair).unwrap();
        assert_eq!(w.path_cf().last().unwrap(), &exact_pair(&[f(dx+dx),pair[0].clone()]));
        assert!(out.witness_cf(dx,0.).unwrap().is_none());
    }
}
