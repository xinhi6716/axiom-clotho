//! Predict how the signed target contrast could change with **every** possible
//! report of a frozen, independent finite reference read. No report is input
//! when constructing the profile. A later section uses the original finite
//! operator; neither its timestamp centroid nor a separately fitted path enters.
//!
//! Project the convex polytope of attainable increments to (raw mean, contrast).
//! Two end-support queries give its upper endpoints. A support query normal to
//! their chord either certifies a true edge or produces a new vertex strictly
//! above it; apply the same construction to the reflected ordinate for the lower
//! hull. Each selected vertex retains its *original* attaining increments.
//! A symmetric hard report error is a horizontal Minkowski segment: on the
//! increasing part of either directed hull translate left by the error, on its
//! decreasing part translate right, and extend its maximum plateau between
//! them. Interpolating neighboring witnesses reconstructs a real common trace
//! and a single allowable report error at any feasible reported value.
//! Convexity and deterministic bounds, not observation probabilities, are used.

use super::{cf, reference_design, signed, zero, ApertureTimeAtom, Design, Exact, Path, Rat};

#[derive(Clone, Debug)]
struct Vertex {
    report: Rat,
    path: Path,
}

#[derive(Clone, Debug)]
struct Body {
    design: Design,
    // Increasing report on each chain; contains a single vertex if the
    // corresponding report has singleton support.
    hulls: [Vec<Vertex>; 2],
}

/// A profile is a conditional geometric forecast, not an observed read.
#[derive(Clone, Debug)]
pub struct ReferenceReadProfile {
    status: &'static str,
    body: Option<Body>,
}

#[derive(Clone, Debug)]
pub struct ReportSection {
    status: &'static str,
    /// (target, attained raw reference, report error), lower then upper target.
    records: Option<[[Rat; 3]; 2]>,
    paths: Option<[Vec<[Rat; 2]>; 2]>,
}

fn raw_chain(d: &Design, up: bool) -> Result<Vec<Path>, String> {
    let y: Vec<_> = d.a.iter().map(|x| signed(x, up)).collect();
    let neg_b: Vec<_> = d.b.iter().map(|x| zero().sub(x)).collect();
    let first = d.pick(&neg_b, &y);
    let last = d.pick(&d.b, &y);
    if first.reference == last.reference {
        return Ok(vec![first]);
    }
    let mut chain = vec![first];
    let mut pending = vec![last];
    while let Some(right) = pending.pop() {
        let left = chain.last().expect("nonempty chain");
        let dx = right.reference.sub(&left.reference);
        let dy = signed(&right.contrast.sub(&left.contrast), up);
        // No slope division; maximize dx*(signed target) - dy*(raw reference).
        let key: Vec<_> = y.iter().zip(&d.b).map(|(a, b)| dx.mul(a).sub(&dy.mul(b))).collect();
        let middle = d.pick(&key, &d.b);
        let lift = dx.mul(&signed(&middle.contrast.sub(&left.contrast), up))
            .sub(&dy.mul(&middle.reference.sub(&left.reference)));
        if lift == zero() {
            chain.push(right);
        } else if lift > zero() && left.reference < middle.reference && middle.reference < right.reference {
            pending.push(right);
            pending.push(middle);
        } else {
            return Err("inconsistent exact reference hull support".into());
        }
    }
    Ok(chain)
}

// Dilation avoids putting any floating-point bound on the absolute report.
fn reported_chain(raw: Vec<Path>, error: &Rat, up: bool) -> Vec<Vertex> {
    let peak = raw.iter().map(|p| signed(&p.contrast, up)).max().expect("nonempty hull");
    let is_peak = |p: &Path| signed(&p.contrast, up) == peak;
    let first = raw.iter().position(is_peak).expect("has maximum");
    let last = raw.iter().rposition(is_peak).expect("has maximum");
    let mut out = Vec::new();
    for p in &raw[..=first] {
        out.push(Vertex { report: p.reference.sub(error), path: p.clone() });
    }
    for p in &raw[last..] {
        let report = p.reference.add(error);
        if out.last().map_or(false, |v| v.report == report) { continue; }
        out.push(Vertex { report, path: p.clone() });
    }
    out
}

pub(super) fn knot_values(d: &Design, p: &Path) -> Vec<[Rat; 2]> {
    let mut value = d.center.clone();
    d.times.iter().enumerate().map(|(i, t)| {
        let knot = [t.clone(), value.clone()];
        if let Some(step) = p.increments.get(i) { value = value.add(step); }
        knot
    }).collect()
}

fn section_path(d: &Design, chain: &[Vertex], report: &Rat) -> Path {
    match chain.binary_search_by(|v| v.report.cmp(report)) {
        Ok(i) => chain[i].path.clone(),
        Err(i) => {
            let (l, h) = (&chain[i - 1], &chain[i]);
            let f = report.sub(&l.report).div(&h.report.sub(&l.report));
            d.at(l.path.increments.iter().zip(&h.path.increments)
                .map(|(a, b)| a.add(&f.mul(&b.sub(a)))).collect())
        }
    }
}

impl ReferenceReadProfile {
    pub fn status(&self) -> &'static str { self.status }

    /// Possible observed reports, including the registered symmetric read error.
    pub fn report_support_cf(&self) -> Option<[Exact; 2]> {
        self.body.as_ref().map(|b| {
            let h = &b.hulls[0];
            [cf(&h[0].report), cf(&h.last().expect("nonempty").report)]
        })
    }

    /// Lower then upper piecewise-linear boundary, each ordered by report.
    /// Entries are [reported reference voltage, first-minus-second contrast].
    pub fn frontiers_cf(&self) -> Option<[Vec<[Exact; 2]>; 2]> {
        self.body.as_ref().map(|b| std::array::from_fn(|i|
            b.hulls[i].iter().map(|v| [cf(&v.report), cf(&v.path.contrast)]).collect()))
    }

    /// Score an actual reported value without refitting, rounding the bounded
    /// reading into a floating interval, or extrapolating beyond report support.
    pub fn section(&self, report_v: f64) -> Result<ReportSection, String> {
        if !report_v.is_finite() { return Err("finite reported reference required".into()); }
        Ok(self.section_exact(&Rat::from_f64(report_v)))
    }

    fn section_exact(&self, report: &Rat) -> ReportSection {
        let empty = |status| ReportSection { status, records: None, paths: None };
        let Some(body) = self.body.as_ref() else { return empty(self.status); };
        let h = &body.hulls[0];
        if *report < h[0].report || *report > h.last().expect("nonempty").report {
            return empty("incompatible_reference_report");
        }
        let ends: [Path; 2] = std::array::from_fn(|i| section_path(&body.design, &body.hulls[i], report));
        ReportSection {
            status: "issued",
            records: Some(std::array::from_fn(|i| {
                let p = &ends[i];
                [p.contrast.clone(), p.reference.clone(), report.sub(&p.reference)]
            })),
            paths: Some(std::array::from_fn(|i| knot_values(&body.design, &ends[i]))),
        }
    }
}

impl ReportSection {
    pub fn status(&self) -> &'static str { self.status }
    pub fn bounds_cf(&self) -> Option<[Exact; 2]> {
        self.records.as_ref().map(|r| std::array::from_fn(|i| cf(&r[i][0])))
    }
    /// Each entry is [actual noiseless reference mean, additive read error].
    pub fn reference_and_error_cf(&self) -> Option<[[Exact; 2]; 2]> {
        self.records.as_ref().map(|r| std::array::from_fn(|i| [cf(&r[i][1]), cf(&r[i][2])]))
    }
    pub fn witness_paths_cf(&self) -> Option<[Vec<[Exact; 2]>; 2]> {
        self.paths.as_ref().map(|p| std::array::from_fn(|i|
            p[i].iter().map(|[t, v]| [cf(t), cf(v)]).collect()))
    }
}

/// All weights are the actual discrete registered read operators. Exact equal
/// endpoint offsets, a common path, a symmetric hard error independent of trace,
/// and a hard slope bound are model assumptions that need independent evidence.
/// A HOLD has no issued support. Availability before a future target is a
/// separate qualification; the profile itself establishes no causal timing.
pub fn reference_read_profile(
    first: &[ApertureTimeAtom], second: &[ApertureTimeAtom], reference: &[ApertureTimeAtom],
    endpoint_times_s: [f64; 2], same_endpoint_zero_v: f64, rate_v_per_s: Option<f64>,
    symmetric_read_error_v: Option<f64>, independently_qualified: bool,
) -> Result<ReferenceReadProfile, String> {
    if symmetric_read_error_v.map_or(false, |e| !e.is_finite() || e < 0.) {
        return Err("finite nonnegative symmetric read error required".into());
    }
    let d = reference_design(first, second, reference, endpoint_times_s, same_endpoint_zero_v, rate_v_per_s)?;
    let hold = |status| ReferenceReadProfile { status, body: None };
    if !independently_qualified { return Ok(hold("unqualified_reference_aperture")); }
    let Some(design) = d else { return Ok(hold("missing_drift_rate")); };
    let Some(error) = symmetric_read_error_v else { return Ok(hold("missing_reference_error")); };
    let e = Rat::from_f64(error);
    let hulls = [reported_chain(raw_chain(&design, false)?, &e, false),
                 reported_chain(raw_chain(&design, true)?, &e, true)];
    Ok(ReferenceReadProfile { status: "issued", body: Some(Body { design, hulls }) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atoms(ts: &[(f64, u32)]) -> Vec<ApertureTimeAtom> {
        ts.iter().map(|&(time_s, weight)| ApertureTimeAtom { time_s, weight }).collect()
    }

    fn mean(weights: &[u32; 5], y: &[Rat; 5]) -> Rat {
        let total: i64 = weights.iter().map(|&w| i64::from(w)).sum();
        weights.iter().zip(y).fold(zero(), |s, (&w, x)| s.add(&Rat::from_i64(i64::from(w)).mul(x)))
            .div(&Rat::from_i64(total))
    }

    // Independent exhaustive raw vertices on 4 equal cells with caps +/-1
    // and zero-sum increments. All vertices have two +1 and two -1 entries.
    // Convexify their projections and the two noise endpoints: extrema of
    // any vertical section appear on some segment joining two input points.
    fn vertices(a: &[u32; 5], b: &[u32; 5], r: &[u32; 5], error: &Rat) -> Vec<[Rat; 2]> {
        let mut v = Vec::new();
        for bits in 0_u32..16 {
            if bits.count_ones() != 2 { continue; }
            let mut height = 0;
            let mut y: [Rat; 5] = std::array::from_fn(|_| zero());
            for j in 0..4 {
                height += if bits & (1 << j) != 0 { 1 } else { -1 };
                y[j + 1] = Rat::from_i64(height);
            }
            let x = mean(r, &y);
            let target = mean(a, &y).sub(&mean(b, &y));
            v.push([x.sub(error), target.clone()]); v.push([x.add(error), target]);
        }
        v
    }

    fn oracle(points: &[[Rat; 2]], x: &Rat) -> Option<[Rat; 2]> {
        let mut y = Vec::new();
        for a in points {
            if a[0] == *x { y.push(a[1].clone()); }
            for b in points {
                if a[0] < *x && *x < b[0] {
                    y.push(a[1].add(&x.sub(&a[0]).mul(&b[1].sub(&a[1])).div(&b[0].sub(&a[0]))));
                }
            }
        }
        Some([y.iter().min()?.clone(), y.iter().max()?.clone()])
    }

    #[test]
    fn all_report_sections_match_independent_projected_vertex_pairs_and_rebuild_three_original_reads() {
        let at = |w: &[u32; 5]| -> Vec<_> {
            w.iter().enumerate().filter(|(_, w)| **w != 0)
                .map(|(j, &weight)| ApertureTimeAtom { time_s: j as f64, weight }).collect()
        };
        let mut checked = 0;
        for (a, b, r) in [
            ([1,2,3,5,4], [2,4,1,0,3], [1,0,2,4,3]),
            ([1,2,3,4,1], [1,1,2,1,2], [0,3,2,1,0]),
            ([2,0,1,0,2], [0,1,0,1,0], [0,1,0,1,0]),
            ([0,0,1,0,0], [1,0,0,0,1], [1,0,0,0,1]),
        ] {
            for eps in [0., 0.375] {
                let e = Rat::from_f64(eps);
                let p = reference_read_profile(&at(&a), &at(&b), &at(&r), [0.,4.], 0., Some(1.), Some(eps), true).unwrap();
                let vertices = vertices(&a, &b, &r, &e);
                let bdy = p.body.as_ref().unwrap();
                let mut probes: Vec<_> = (-10..=10).map(|i| Rat::from_i64(i).div(&Rat::from_i64(8))).collect();
                for h in &bdy.hulls {
                    for v in h { probes.push(v.report.clone()); }
                    for pair in h.windows(2) {
                        assert!(pair[0].report < pair[1].report);
                        probes.push(pair[0].report.add(&pair[1].report).div(&Rat::from_i64(2)));
                    }
                }
                for x in probes {
                    let expected = oracle(&vertices, &x);
                    let out = p.section_exact(&x);
                    assert_eq!(out.bounds_cf(), expected.as_ref().map(|s| [cf(&s[0]), cf(&s[1])]));
                    if let (Some(records), Some(paths)) = (&out.records, &out.paths) {
                        for (record, path) in records.iter().zip(paths) {
                            assert_eq!(record[1].add(&record[2]), x);
                            assert!(record[2] <= e && record[2] >= zero().sub(&e));
                            assert_eq!(path.first().unwrap()[1], zero());
                            assert_eq!(path.last().unwrap()[1], zero());
                            assert!(path.windows(2).all(|w| {
                                let d = w[1][1].sub(&w[0][1]); let t = w[1][0].sub(&w[0][0]);
                                d <= t && d >= zero().sub(&t)
                            }));
                            // Interpolate a missing integer knot only to check the
                            // physical path; weights at that knot were zero.
                            let y: [Rat; 5] = std::array::from_fn(|j| {
                                let t=Rat::from_i64(j as i64);
                                let edge=path.windows(2).find(|w| w[0][0]<=t && t<=w[1][0]).unwrap();
                                edge[0][1].add(&t.sub(&edge[0][0]).mul(&edge[1][1].sub(&edge[0][1]))
                                    .div(&edge[1][0].sub(&edge[0][0])))
                            });
                            assert_eq!(mean(&a,&y).sub(&mean(&b,&y)),record[0]);
                            assert_eq!(mean(&r,&y), record[1]);
                            checked += 1;
                        }
                    } else { assert_eq!(out.status(), "incompatible_reference_report"); }
                }
            }
        }
        assert!(checked>150);
    }

    #[test]
    fn small_error_is_not_rounded_at_large_endpoint_and_centroid_is_not_a_read() {
        let first=atoms(&[(0.5,1)]);
        let second=atoms(&[(0.,1),(1.,1)]);
        let finite=atoms(&[(0.25,1),(0.75,1)]);
        let c=2_f64.powi(53);
        let q=|r: &[ApertureTimeAtom], e| {
            reference_read_profile(&first,&second,r,[0.,1.],c,Some(1.),Some(e),true).unwrap()
        };
        let q0=q(&finite,0.);
        assert_eq!(q0.section(c).unwrap().bounds_cf(),Some([-0.25,0.25].map(|v|cf(&Rat::from_f64(v)))));
        let qe=q(&first,0.125);
        assert_eq!(qe.section(c).unwrap().bounds_cf(),Some([-0.125,0.125].map(|v|cf(&Rat::from_f64(v)))));
        // c+0.125 rounds back to c in f64. The exact profile does not.
        assert_eq!(c+0.125,c);
        assert_eq!(q(&first,0.).section(c).unwrap().bounds_cf(),Some([cf(&zero()),cf(&zero())]));
        assert!(qe.section(f64::NAN).is_err());
        assert!(qe.frontiers_cf().is_some());
    }

    #[test]
    fn holds_and_singleton_support_are_not_empty_or_ordinary_zero_width_profiles() {
        let a=atoms(&[(0.,1)]);
        let run=|rate,err,ok|reference_read_profile(&a,&a,&a,[0.,1.],3.,rate,err,ok);
        for (rate,eps,ok,status) in [(None,None,true,"missing_drift_rate"),(Some(1.),None,true,"missing_reference_error"),(None,None,false,"unqualified_reference_aperture")] {
            let p=run(rate,eps,ok).unwrap();
            assert_eq!(p.status(),status);
            assert_eq!(p.section(3.).unwrap().status(),status);
            assert!(p.report_support_cf().is_none());
        }
        assert!(run(None,Some(-1.),false).is_err());
        let p=run(Some(0.),Some(0.),true).unwrap();
        assert_eq!(p.report_support_cf(),Some([cf(&Rat::from_i64(3)),cf(&Rat::from_i64(3))]));
        let at=p.section(3.).unwrap();
        assert_eq!(at.status(),"issued"); assert!(at.witness_paths_cf().is_some());
        assert_eq!(at.reference_and_error_cf().unwrap()[0], [cf(&Rat::from_i64(3)), cf(&zero())]);
    }
}

#[cfg(test)]
impl ReferenceReadProfile {
    pub(super) fn max_width_on_recorded_hulls_for_tests(&self) -> Rat {
        let body=self.body.as_ref().unwrap();
        body.hulls.iter().flatten().map(|v|{
            let out=self.section_exact(&v.report).records.unwrap();
            out[1][0].sub(&out[0][0])
        }).max().unwrap()
    }
}
