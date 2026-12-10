//! Delayed point readings and the signed contrast must share a trajectory.
//!
//! On a line with a two-sided slope bound, the exact dynamic-programming
//! value as a function of the newest offset is concave and piecewise linear.
//! For previous value function V, step radius r and signed weight w, its next
//! value at x is w*x + max V(y) over feasible y in [x-r,x+r]. The maximum
//! occurs at a previous maximizer clamped to that interval and its domain.
//! Thus the two old branches shift by -r and +r about a horizontal plateau;
//! only their translated knots, the plateau edges and new hard endpoints are
//! needed. Backtracking these same maxima gives actual original slot values.
//! Minima follow by negating all signed weights. No slope, time, bound or
//! contrast is discretized. With n distinct times there are O(n) breakpoints
//! per step, not exponentially many raw path corners.

use super::{exact_pair, f, Arc, CausalPathForecast, CausalPathWitness, Exact, Pair, PathPlan, Prefix, Rat};

#[derive(Clone, Debug)]
struct End {
    contrast: Rat,
    // Values at the boundary followed by each distinct registered time in order.
    values: Vec<Rat>,
}

#[derive(Clone, Debug)]
struct Body {
    prefix: Arc<Prefix>,
    times: Vec<Rat>,
    ends: [End; 2],
}

/// Conditional range of the *original* registered signed contrast after
/// receipt of the supplied point bands. This is not a better past forecast.
#[derive(Clone, Debug)]
pub struct ConditionedCausalContrast {
    status: &'static str,
    body: Option<Body>,
}

fn floor_or_ceiling(x: &Rat, low: &Rat, high: &Rat) -> Rat {
    x.clone().max(low.clone()).min(high.clone())
}

fn peak(curve: &[Pair]) -> &Pair {
    // Equal maxima may have distinct x; either is a valid predecessor.
    curve.iter().max_by(|a, b| a[1].cmp(&b[1])).expect("nonempty value function")
}

fn evaluate(curve: &[Pair], x: &Rat) -> Rat {
    match curve.binary_search_by(|k| k[0].cmp(x)) {
        Ok(i) => curve[i][1].clone(),
        Err(i) => {
            let l = &curve[i - 1];
            let h = &curve[i];
            l[1].add(&x.sub(&l[0]).mul(&h[1].sub(&l[1])).div(&h[0].sub(&l[0])))
        }
    }
}

fn maximize(plan: &PathPlan, caps: &[Option<Pair>], sign: i64) -> Option<End> {
    let zero = f(0.);
    let mut curve = vec![[plan.prefix.band[0].clone(), zero.clone()]];
    if plan.prefix.band[1] != plan.prefix.band[0] {
        curve.push([plan.prefix.band[1].clone(), zero.clone()]);
    }
    let mut peaks = Vec::with_capacity(plan.nodes.len());
    for (i, node) in plan.nodes.iter().enumerate() {
        let r = &node.reach;
        let mut lo = curve[0][0].sub(r);
        let mut hi = curve.last().expect("nonempty")[0].add(r);
        if let Some(cap) = &caps[i] {
            lo = lo.max(cap[0].clone());
            hi = hi.min(cap[1].clone());
        }
        if lo > hi { return None; }
        let m = &peak(&curve)[0];
        peaks.push(m.clone());
        let mut xs = vec![lo.clone(), hi.clone()];
        for knot in &curve {
            let x = &knot[0];
            if x <= m {
                let shifted = x.sub(r);
                if lo < shifted && shifted < hi { xs.push(shifted); }
            }
            if x >= m {
                let shifted = x.add(r);
                if lo < shifted && shifted < hi { xs.push(shifted); }
            }
        }
        xs.sort();
        xs.dedup();
        // tail_i - tail_{i+1} is the *sum* of the registered weights at
        // this time, even for repeated or mutually cancelling roles.
        let later = plan.nodes.get(i + 1).map_or(&zero, |n| &n.tail_weight);
        let weight = node.tail_weight.sub(later).mul(&Rat::from_i64(sign));
        let next = xs.into_iter().map(|x| {
            let y = floor_or_ceiling(m, &x.sub(r), &x.add(r));
            // m was in the previous domain, which overlaps [x-r,x+r].
            // Clamping m to the latter is therefore in both domains.
            let v = evaluate(&curve, &y).add(&weight.mul(&x));
            [x, v]
        }).collect();
        curve = next;
    }
    let best = peak(&curve);
    let mut values = Vec::with_capacity(plan.nodes.len() + 1);
    let mut x = best[0].clone();
    values.push(x.clone());
    for (m, n) in peaks.iter().zip(&plan.nodes).rev() {
        x = floor_or_ceiling(m, &x.sub(&n.reach), &x.add(&n.reach));
        values.push(x.clone());
    }
    values.reverse();
    Some(End { contrast: best[1].mul(&Rat::from_i64(sign)), values })
}

fn raw_witness(body: &Body, values: &[Rat]) -> CausalPathWitness {
    let boundary = &values[0];
    let original = body.prefix.history.witness_exact(boundary, boundary)
        .expect("every point of the conditioned boundary is attained");
    let suffix = body.times.iter().zip(&values[1..]).filter_map(|(t, v)| {
        if t > &body.prefix.time { Some([t.clone(), v.clone()]) } else { None }
    }).collect();
    CausalPathWitness { original, suffix }
}

impl CausalPathForecast {
    /// Update only on delayed hard **point** bands in original slot order.
    /// `None` imposes no measurement. It neither imputes a zero nor removes
    /// the slot's signed weight. Roles at equal times constrain one value.
    /// A compound finite average or a marginal confidence interval is not a
    /// hard point band. Callers establish acquisition identity and availability.
    pub fn condition_on_bands(&self, bands: &[Option<[f64; 2]>])
        -> Result<ConditionedCausalContrast, String> {
        if bands.len() != self.count || bands.iter().flatten().any(|b|
            !b[0].is_finite() || !b[1].is_finite() || b[0] > b[1]) {
            return Err("supply a finite ordered hard band or null for every registered slot".into());
        }
        let hold = |status| Ok(ConditionedCausalContrast { status, body: None });
        let Some(plan) = &self.plan else { return hold(self.status); };
        let mut caps = Vec::with_capacity(plan.nodes.len());
        for node in &plan.nodes {
            let mut cap: Option<Pair> = None;
            for &i in &node.roles {
                if let Some(b) = bands[i] {
                    let [lo, hi] = b.map(f);
                    cap = Some(match cap {
                        None => [lo, hi],
                        Some([l, h]) => [l.max(lo), h.min(hi)],
                    });
                }
            }
            if cap.as_ref().map_or(false, |b| b[0] > b[1]) {
                return hold("incompatible_point_bands");
            }
            caps.push(cap);
        }
        let Some(lo) = maximize(plan, &caps, -1) else { return hold("incompatible_point_bands"); };
        let hi = maximize(plan, &caps, 1).expect("common feasible domain for both signed directions");
        Ok(ConditionedCausalContrast { status: "conditioned", body: Some(Body {
            prefix: Arc::clone(&plan.prefix), times: plan.nodes.iter().map(|n| n.time.clone()).collect(),
            ends: [lo, hi],
        }) })
    }
}

impl ConditionedCausalContrast {
    pub fn status(&self) -> &'static str { self.status }
    /// Attained closed [minimum,maximum]; never independent slot extrema.
    pub fn contrast_band_cf(&self) -> Option<[Exact; 2]> {
        let body = self.body.as_ref()?;
        Some(exact_pair(&[body.ends[0].contrast.clone(), body.ends[1].contrast.clone()]))
    }
    /// Minimum and maximum witnesses include the original four raw calibration
    /// equations, the common prefix state, and one knot per distinct future time.
    pub fn extreme_witnesses(&self) -> Option<[CausalPathWitness; 2]> {
        let body = self.body.as_ref()?;
        Some(std::array::from_fn(|i| raw_witness(body, &body.ends[i].values)))
    }
    /// Jointly score an additional, separately acquired hard band for the
    /// same signed contrast. A hit returns a single *attained* contrast and
    /// a complete raw-prefix / delayed-point path, not marginal overlap.
    /// The closed feasible path set is convex. Between two attained extremes
    /// every intermediate contrast has a path obtained by interpolating their
    /// suffixes and the common boundary. Reconstruct the original raw prefix
    /// for that interpolated boundary rather than borrowing a raw endpoint
    /// witness. This never changes the cold issue or the point-conditioned set.
    pub fn witness_for_contrast_cf(&self, band: [f64; 2])
        -> Result<Option<(Exact, CausalPathWitness)>, String> {
        if !band[0].is_finite() || !band[1].is_finite() || band[0] > band[1] {
            return Err("an ordered finite delayed signed-contrast band is required".into());
        }
        let Some(body) = &self.body else { return Ok(None); };
        let [lo, hi] = &body.ends;
        let value = f(band[0]).max(lo.contrast.clone());
        if value > f(band[1]).min(hi.contrast.clone()) { return Ok(None); }
        let path = if value == lo.contrast {
            raw_witness(body, &lo.values)
        } else if value == hi.contrast {
            raw_witness(body, &hi.values)
        } else {
            // The two distinct endpoints bracket the requested value strictly.
            let fraction = value.sub(&lo.contrast).div(&hi.contrast.sub(&lo.contrast));
            let values = lo.values.iter().zip(&hi.values).map(|(l, h)|
                l.add(&fraction.mul(&h.sub(l)))).collect::<Vec<_>>();
            raw_witness(body, &values)
        };
        Ok(Some((super::cf(&value), path)))
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{condition_last_anchor, CausalContrastTerm, CausalLastAnchor};
    use super::super::tests::read_cf;
    use crate::iv_swapped_reference::{calibrate_swapped_reference, SwappedReference};

    fn origin(rad: f64, rate: f64) -> CausalLastAnchor {
        let b = [-rad,rad];
        let z = Some([0.,0.]);
        let raw = SwappedReference { raw_v:[[0.,0.],b,[0.,0.],b], pre_shape_v:z,
            baseline_drift_v:z, shape_drift_v:z, pre_zero_v:Some(b), post_zero_v:Some(b), qualified:true };
        condition_last_anchor(&calibrate_swapped_reference(&raw).unwrap(),[0.;2],&[],Some(rate),true).unwrap()
    }
    fn term(time:f64, weight:f64) -> CausalContrastTerm { CausalContrastTerm {time,weight} }
    fn observed(w:&CausalPathWitness, terms:&[CausalContrastTerm], caps:&[Option<[f64;2]>], rate:f64)->Rat {
        let path=w.path_cf().iter().map(|p|[read_cf(&p[0]),read_cf(&p[1])]).collect::<Vec<_>>();
        for p in path.windows(2) {
            let reach=p[1][0].sub(&p[0][0]).mul(&f(rate));
            assert!(p[1][0]>p[0][0] && p[0][1].sub(&reach)<=p[1][1] && p[1][1]<=p[0][1].add(&reach));
        }
        assert_eq!(w.raw_cf().len(),10);
        let mut total=f(0.);
        for (t,cap) in terms.iter().zip(caps) {
            let y=&path.iter().find(|p| p[0]==f(t.time)).unwrap()[1];
            if let Some(b)=cap {assert!(f(b[0])<=*y && *y<=f(b[1]));}
            total=total.add(&f(t.weight).mul(y));
        }
        total
    }

    #[test]
    fn one_read_sharpens_second_difference_without_modifying_the_cold_issue() {
        let p=origin(0.,1.);
        let t=[term(1.,1.),term(2.,-2.),term(3.,1.)];
        let cold=p.forecast_path(&t).unwrap();
        let caps=[None,Some([2.,2.]),None];
        let cond=cold.condition_on_bands(&caps).unwrap();
        assert_eq!(cond.status(),"conditioned");
        assert_eq!(cold.contrast_band_cf(),Some(exact_pair(&[-2.,2.].map(f))));
        assert_eq!(cond.contrast_band_cf(),Some(exact_pair(&[-2.,0.].map(f))));
        for (w,value) in cond.extreme_witnesses().unwrap().iter().zip([-2.,0.]) {
            assert_eq!(observed(w,&t,&caps,1.),f(value));
        }
    }

    #[test]
    fn independent_integral_path_oracle_covers_unequal_weights_slopes_and_sparse_bands() {
        // With integral limits and a unit difference matrix, vertices are integral:
        // every vertex is composed of tight step chains fixed to at least one bound.
        let p=origin(1.,1.);
        let mut combos=0;
        for a in [-2.,0.,1.] {for b in [-1.,1.,2.] {
            let t=[term(3.,a),term(0.,-0.5),term(2.,b),term(1.,2.),term(2.,-1.)];
            let cold=p.forecast_path(&t).unwrap();
            let boxes=[None,Some([-3.,-2.]),Some([-1.,0.]),Some([0.,1.]),Some([2.,3.])];
            for &end in &boxes {for &mid in &boxes {for &tie in &boxes {
                let caps=[end,None,mid,None,tie];
                let mut values=Vec::new();
                for z0 in -1..=1 {for s1 in -1..=1 {for s2 in -1..=1 {for s3 in -1..=1 {
                    let z1=z0+s1;let z2=z1+s2;let z3=z2+s3;
                    let ys=[z3,z0,z2,z1,z2].map(f64::from);
                    if ys.iter().zip(&caps).all(|(y,c)| c.map_or(true,|[l,h]|l<=*y && *y<=h)) {
                        values.push(t.iter().zip(ys).map(|(term,y)|term.weight*y).sum::<f64>());
                    }
                }}}}
                let cond=cold.condition_on_bands(&caps).unwrap();
                if values.is_empty() {
                    assert_eq!(cond.status(),"incompatible_point_bands");
                    assert!(cond.extreme_witnesses().is_none());
                }else{
                    let lo=values.iter().copied().fold(f64::INFINITY,f64::min);
                    let hi=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                    assert_eq!(cond.contrast_band_cf(),Some(exact_pair(&[lo,hi].map(f))));
                    for (w,v) in cond.extreme_witnesses().unwrap().iter().zip([lo,hi]) {
                        assert_eq!(observed(w,&t,&caps,1.),f(v));
                    }
                }
                combos+=1;
            }}}
        }}
        assert_eq!(combos,1125);
    }

    #[test]
    fn cold_and_delayed_supports_agree_without_observations_and_validate_holds() {
        let p=origin(0.125,0.25);
        let t=[term(3.,0.),term(0.5,-2.),term(1.25,1.),term(0.,0.5)];
        let cold=p.forecast_path(&t).unwrap();
        assert_eq!(cold.condition_on_bands(&[None;4]).unwrap().contrast_band_cf(),cold.contrast_band_cf());
        assert!(cold.condition_on_bands(&[None;3]).is_err());
        assert!(cold.condition_on_bands(&[Some([1.,0.]),None,None,None]).is_err());
        assert!(cold.condition_on_bands(&[Some([f64::NAN,1.]),None,None,None]).is_err());
        let held=p.forecast_path(&[term(-1.,1.)]).unwrap();
        assert_eq!(held.condition_on_bands(&[None]).unwrap().status(),"target_precedes_conditioned_prefix");
        let frozen=origin(0.375,0.).forecast_path(&[term(0.,2.),term(2.,-1.)]).unwrap();
        let none=frozen.condition_on_bands(&[Some([1.,1.]),None]).unwrap();
        assert!(none.contrast_band_cf().is_none());
        assert_eq!(frozen.condition_on_bands(&[Some([-1.,1.]),Some([0.5,1.])]).unwrap()
            .contrast_band_cf(),None); // incompatible across distinct times at zero rate
    }
    #[test]
    fn same_delayed_contrast_cannot_be_scored_against_an_incompatible_point_history() {
        let cold=origin(0.,1.).forecast_path(&[term(1.,1.),term(2.,-2.),term(3.,1.)]).unwrap();
        let caps=[None,Some([2.,2.]),None];
        let after=cold.condition_on_bands(&caps).unwrap();
        assert!(cold.condition_on_bands(&[None;3]).unwrap().witness_for_contrast_cf([2.,2.]).unwrap().is_some());
        assert!(after.witness_for_contrast_cf([2.,2.]).unwrap().is_none());
        for x in [-2.,-1.375,0.] {
            let (v,w)=after.witness_for_contrast_cf([x,x]).unwrap().unwrap();
            assert_eq!(read_cf(&v),f(x));
            assert_eq!(observed(&w,&[term(1.,1.),term(2.,-2.),term(3.,1.)],&caps,1.),f(x));
        }
        let (v,_)=after.witness_for_contrast_cf([-4.,-2.]).unwrap().unwrap();
        assert_eq!(read_cf(&v),f(-2.));
        assert!(after.witness_for_contrast_cf([1.,-1.]).is_err());
        assert!(after.witness_for_contrast_cf([0.,f64::INFINITY]).is_err());
    }

    #[test]
    fn nonbinary_interior_score_reconstructs_original_raw_at_interpolated_boundary() {
        let p=origin(1.,0.);
        let terms=[term(2.,4.),term(1.,-1.)];
        let caps=[Some([-0.5,0.5]),None];
        let end=p.forecast_path(&terms).unwrap().condition_on_bands(&caps).unwrap();
        let (v,w)=end.witness_for_contrast_cf([1.,1.]).unwrap().unwrap();
        let third=f(1.).div(&f(3.));
        assert_eq!(read_cf(&v),f(1.));
        assert_eq!(observed(&w,&terms,&caps,0.),f(1.));
        assert!(w.path_cf().iter().all(|k|read_cf(&k[1])==third));
        let raw=w.raw_cf().iter().map(read_cf).collect::<Vec<_>>();
        assert_eq!(&raw[..2], &[third.clone(),third]);
        assert_eq!(raw[6],raw[2]);
        assert_eq!(raw[7],raw[2].add(&raw[3]).add(&raw[0]));
        assert_eq!(raw[8],raw[2].add(&raw[3]).add(&raw[4]).add(&raw[5]));
        assert_eq!(raw[9],raw[2].add(&raw[4]).add(&raw[1]));
    }

    #[test]
    fn singleton_contrast_and_incompatible_prior_do_not_attempt_interpolation() {
        let p=origin(1.,0.);
        let cold=p.forecast_path(&[term(3.,1.),term(3.,-1.)]).unwrap();
        let z=cold.condition_on_bands(&[None,None]).unwrap();
        assert!(z.witness_for_contrast_cf([-0.,0.]).unwrap().is_some());
        assert!(z.witness_for_contrast_cf([f64::from_bits(1),1.]).unwrap().is_none());
        let invalid=cold.condition_on_bands(&[Some([-1.,-0.5]),Some([0.,1.])]).unwrap();
        assert!(invalid.witness_for_contrast_cf([0.,0.]).unwrap().is_none());
        assert!(invalid.witness_for_contrast_cf([f64::NAN,1.]).is_err());
    }

}
