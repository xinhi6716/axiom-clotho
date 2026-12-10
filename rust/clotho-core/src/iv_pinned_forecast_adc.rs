//! Minimax ADC thresholds in the physical units of a scalar forecast.
//!
//! Both endpoint values are **independently known at design time**. The right
//! endpoint is not a measurement from the future. Between the pins, z is
//! absolutely continuous, |z'|<=rate. The nonperturbing probe x=z(p) reports
//! raw Y=x+e with an independent hard error e in [l,r]. The future target is
//! t=z(q). With left/probe/target/right times ordered, let a,h,c denote the
//! rate times those three elapsed durations. Exactly the feasible paths satisfy
//! |x-left|<=a, |t-x|<=h and |right-t|<=c: interpolate each straight segment.
//! This also covers a probe coinciding with the left pin, with no vertical step.
//!
//! Let [L,R] be the projected cold target range and [P,Q] the projected probe
//! range. For a reachable raw bin [b0,b1], the projected target range equals
//! [max(L,b0-r-h),min(R,b1-l+h)], taking the first/last bin as unbounded on
//! the outside. The implementation intersects the actual feasible probe first
//! and provides two original path witnesses. Cut ties may report either code.
//!
//! Write w=R-L and d=r-l. A continuous observation still leaves worst width
//! min(w,2h+d). When w>2h+d, every k-bin threshold ADC partitions the raw
//! interval J=[L+h+r,R-h+l]; one portion [y0,y1] has length >= |J|/k.
//! Its low world takes x=y0-r,t=x-h and its high world x=y1-l,t=x+h.
//! Both x's are in [P,Q], since P<=L+h and R-h<=Q, and both t's in [L,R].
//! These original feasible worlds may share the same code and differ by
//! 2h+d+y1-y0. Equal subdivisions of J attain that lower bound including both
//! saturation bins. If w<=2h+d, the raw intervals attainable at L and R
//! overlap, so no ADC improves worst width; retain the uniform comparator.
//!
//! This is a mathematical design calculation, not a calibration, read,
//! realization of the exact rational cuts, or claim about any physical device.

use crate::iv_forecast_adc_threshold::{AdcExact, AdcRange};
use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;

/// Physical [probe value, target value, raw noisy probe report].
pub type PinnedAdcWitness = [AdcExact; 3];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedAdcSection {
    pub code: usize,
    pub probe_range_cf: Option<AdcRange>,
    pub target_range_cf: Option<AdcRange>,
    /// Low-target and high-target worlds, respectively.
    pub witnesses_cf: Option<[PinnedAdcWitness; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedAdcPartition {
    /// States how thresholds were placed, especially if the noiseless range collapses.
    pub cut_basis: &'static str,
    pub cuts_cf: Vec<AdcExact>,
    pub worst_width_cf: AdcExact,
    pub sections: Vec<PinnedAdcSection>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedAdcPlan {
    pub status: &'static str,
    pub cold_target_cf: Option<AdcRange>,
    pub cold_probe_cf: Option<AdcRange>,
    pub analog_worst_width_cf: Option<AdcExact>,
    /// Extremes share the *same* raw analog observation.
    pub analog_witnesses_cf: Option<[PinnedAdcWitness; 2]>,
    pub pigeonhole_interval_cf: Option<AdcRange>,
    pub optimal: Option<PinnedAdcPartition>,
    pub uniform: Option<PinnedAdcPartition>,
    /// Worst width at the issue deadline. No transport guarantee means cold.
    pub deadline_worst_width_cf: Option<AdcExact>,
}

fn i(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn range(a: &Rat, b: &Rat) -> AdcRange {
    [cf(a), cf(b)]
}

pub(crate) struct Bridge {
    p: Rat,
    q: Rat,
    l: Rat,
    r: Rat,
    h: Rat,
    el: Rat,
    er: Rat,
}
impl Bridge {
    /// Exact physical bridge limits reused by the shared-reference one-bit planner.
    pub(crate) fn latent_geometry(&self) -> [&Rat; 5] {
        [&self.p, &self.q, &self.l, &self.r, &self.h]
    }

    /// Project one closed raw bin onto [probe low, probe high, target low, target high].
    /// The two end bins may extend to infinity. An unreachable code contributes
    /// no possible observation, hence zero to a worst-case width.
    fn bounds(&self, left: Option<&Rat>, right: Option<&Rat>) -> Option<[Rat; 4]> {
        let a = left.map_or_else(|| self.p.clone(), |y| self.p.clone().max(y.sub(&self.er)));
        let b = right.map_or_else(|| self.q.clone(), |y| self.q.clone().min(y.sub(&self.el)));
        if a > b {
            return None;
        }
        let lo = self.l.clone().max(a.sub(&self.h));
        let hi = self.r.clone().min(b.add(&self.h));
        Some([a, b, lo, hi])
    }
    pub(crate) fn width(&self, left: Option<&Rat>, right: Option<&Rat>) -> Rat {
        self.bounds(left, right)
            .map_or_else(|| i(0), |[_, _, lo, hi]| hi.sub(&lo))
    }
    /// Input raw bounds may be unbounded; output width is exact, before encoding.
    fn section(
        &self,
        code: usize,
        left: Option<&Rat>,
        right: Option<&Rat>,
    ) -> (PinnedAdcSection, Rat) {
        let Some([a,b,lo,hi])=self.bounds(left,right) else {
            return (
                PinnedAdcSection {
                    code,
                    probe_range_cf: None,
                    target_range_cf: None,
                    witnesses_cf: None,
                },
                i(0),
            );
        };
        let world = |x: &Rat, t: &Rat| {
            let mut raw = x.add(&self.el);
            if let Some(y) = left {
                raw = raw.max(y.clone());
            }
            [cf(x), cf(t), cf(&raw)]
        };
        (
            PinnedAdcSection {
                code,
                probe_range_cf: Some(range(&a, &b)),
                target_range_cf: Some(range(&lo, &hi)),
                witnesses_cf: Some([world(&a, &lo), world(&b, &hi)]),
            },
            hi.sub(&lo),
        )
    }
    fn partition(
        &self,
        start: &Rat,
        stop: &Rat,
        bins: usize,
        basis: &'static str,
    ) -> (PinnedAdcPartition, Vec<Rat>) {
        let step = stop.sub(start).div(&i(bins as i64));
        let cuts: Vec<_> = (1..bins)
            .map(|k| start.add(&step.mul(&i(k as i64))))
            .collect();
        (self.partition_cuts(&cuts, basis), cuts)
    }
    pub(crate) fn partition_cuts(&self, cuts: &[Rat], basis: &'static str) -> PinnedAdcPartition {
        let bins = cuts.len() + 1;
        let mut worst = i(0);
        let mut sections = Vec::with_capacity(bins);
        for code in 0..bins {
            let (s, w) = self.section(code, code.checked_sub(1).map(|k| &cuts[k]), cuts.get(code));
            worst = worst.max(w);
            sections.push(s);
        }
        PinnedAdcPartition {
            cut_basis: basis,
            cuts_cf: cuts.iter().map(cf).collect(),
            worst_width_cf: cf(&worst),
            sections,
        }
    }
}

impl PinnedAdcPlan {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            cold_target_cf: None,
            cold_probe_cf: None,
            analog_worst_width_cf: None,
            analog_witnesses_cf: None,
            pigeonhole_interval_cf: None,
            optimal: None,
            uniform: None,
            deadline_worst_width_cf: None,
        }
    }
    /// Apply an attained, delivered optimal-plan code without using a hidden or
    /// late value. A design transport assertion does not substitute for a receipt.
    pub fn target_for_code(
        &self,
        code: Option<usize>,
        attained_and_timely: bool,
    ) -> Result<Option<AdcRange>, String> {
        let Some(c) = code.filter(|_| attained_and_timely) else { return Ok(self.cold_target_cf.clone()); };
        let Some(plan) = &self.optimal else { return Ok(None); };
        let s = plan
            .sections
            .get(c)
            .ok_or("Code outside the frozen physical ADC partition")?;
        s.target_range_cf
            .clone()
            .map(Some)
            .ok_or_else(|| "Code unreachable under the qualified physical bridge".to_string())
    }
}

/// Plan a raw-code quantizer before the probe. Times are on the same clock,
/// [left, probe, target, right]; outputs use the same signal unit as the pins
/// and signed raw measurement error. Rate is a per-time hard bound. A true
/// qualification attests both pins, rate, registration, probe and error model
/// at the design time. It is never inferred from these finite readings.
#[allow(clippy::too_many_arguments)]
pub fn plan_pinned_forecast_adc(
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    bins: usize,
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    guaranteed_timely: bool,
) -> Result<PinnedAdcPlan, String> {
    Ok(plan_with_bridge(
        times,
        pins,
        rate,
        error,
        bins,
        design_time,
        issue_time,
        qualified,
        guaranteed_timely,
    )?
    .0)
}

// Keep physical qualification, ideal-cut construction and witness semantics in
// one place. The discrete-menu planner also needs the exact unencoded cuts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_with_bridge(
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    bins: usize,
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    guaranteed_timely: bool,
) -> Result<(PinnedAdcPlan, Option<(Bridge, Vec<Rat>)>), String> {
    if !times
        .iter()
        .chain(pins.iter())
        .chain(error.iter())
        .all(|v| v.is_finite())
        || !rate.is_finite()
        || rate < 0.0
        || error[0] > error[1]
        || !(1..=64).contains(&bins)
        || !design_time.is_finite()
        || !issue_time.is_finite()
        || times[0] > times[1]
        || design_time > times[1]
        || times[1] > issue_time
        || issue_time >= times[2]
        || times[2] >= times[3]
    {
        return Err("Require finite inputs, left<=probe<=issue<target<right, design<=probe, nonnegative rate, ordered raw errors and 1..=64 bins".into());
    }
    if !qualified {
        return Ok((PinnedAdcPlan::hold("HOLD_UNQUALIFIED"), None));
    }
    // Convert before subtracting, including clocks on opposite sides of zero.
    let [tl, tp, tt, tr] = times.map(Rat::from_f64);
    let [zl, zr] = pins.map(Rat::from_f64);
    let g = Rat::from_f64(rate);
    let a = g.mul(&tp.sub(&tl));
    let h = g.mul(&tt.sub(&tp));
    let c = g.mul(&tr.sub(&tt));
    let ah = a.add(&h);
    let hc = h.add(&c);
    let p = zl.sub(&a).max(zr.sub(&hc));
    let q = zl.add(&a).min(zr.add(&hc));
    let l = zl.sub(&ah).max(zr.sub(&c));
    let r = zl.add(&ah).min(zr.add(&c));
    if p > q || l > r {
        return Ok((PinnedAdcPlan::hold("HOLD_INFEASIBLE_PINS"), None));
    }
    let [el, er] = error.map(Rat::from_f64);
    let b = Bridge {
        p,
        q,
        l,
        r,
        h,
        el,
        er,
    };
    let center = b.el.add(&b.er).div(&i(2));
    let (uniform, uniform_cuts) = if b.p < b.q {
        b.partition(
            &b.p.add(&center),
            &b.q.add(&center),
            bins,
            "UNIFORM_FEASIBLE_PROBE_WITH_ERROR_MIDPOINT",
        )
    } else if b.el < b.er {
        // Known x with variable noise: all physical raw bins may be reached,
        // but none distinguishes any target that was not already known.
        b.partition(
            &b.p.add(&b.el),
            &b.q.add(&b.er),
            bins,
            "UNIFORM_NOISE_ONLY_RAW_SUPPORT",
        )
    } else {
        // Constant raw input. Only code zero is reachable. Any strict cuts
        // above it are equivalent: use unit spacing in the stated signal unit
        // only to encode unreachable bins, not as a physical resolution.
        let y = b.p.add(&b.el);
        b.partition(
            &y,
            &y.add(&i(bins as i64)),
            bins,
            "SINGLE_RAW_LEVEL_OTHER_CODES_UNREACHABLE",
        )
    };
    let start = b.l.add(&b.h).add(&b.er);
    let stop = b.r.sub(&b.h).add(&b.el);
    let ((optimal, ideal_cuts), pigeonhole_interval_cf, y) = if start < stop {
        (
            b.partition(&start, &stop, bins, "MINIMAX_ACTIVE_TARGET_RANGE"),
            Some(range(&start, &stop)),
            start,
        )
    } else {
        // Smallest raw report that can occur at the upper cold target. It
        // also occurs at the lower target since w<=2h+d and both are feasible.
        (
            (uniform.clone(), uniform_cuts),
            None,
            b.p.clone().max(b.r.sub(&b.h)).add(&b.el),
        )
    };
    let (analog, aw) = b.section(0, Some(&y), Some(&y));
    let deadline = if guaranteed_timely {
        optimal.worst_width_cf.clone()
    } else {
        cf(&b.r.sub(&b.l))
    };
    Ok((
        PinnedAdcPlan {
            status: "QUALIFIED_PLAN",
            cold_target_cf: Some(range(&b.l, &b.r)),
            cold_probe_cf: Some(range(&b.p, &b.q)),
            analog_worst_width_cf: Some(cf(&aw)),
            analog_witnesses_cf: analog.witnesses_cf,
            pigeonhole_interval_cf,
            optimal: Some(optimal),
            uniform: Some(uniform),
            deadline_worst_width_cf: Some(deadline),
        },
        Some((b, ideal_cuts)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64, d: i64) -> AdcExact {
        cf(&i(n).div(&i(d)))
    }
    fn sixth(v: &AdcExact) -> i64 {
        let (mut n, mut d) = (1_i64, 0_i64);
        for s in v.1.iter().rev() {
            let t = i64::from_str_radix(s, 2).unwrap();
            (n, d) = (t * n + d, n);
        }
        assert_eq!(6 * n % d, 0);
        if v.0 {
            -6 * n / d
        } else {
            6 * n / d
        }
    }
    #[test]
    fn asymmetric_shifted_physical_bridge_not_a_normalized_surrogate() {
        let p = plan_pinned_forecast_adc(
            [0., 4., 5., 8.],
            [-1., 1.],
            1.,
            [-0.5, 0.25],
            4,
            2.,
            4.5,
            true,
            true,
        )
        .unwrap();
        assert_eq!(p.cold_probe_cf, Some([q(-3, 1), q(3, 1)]));
        assert_eq!(p.cold_target_cf, Some([q(-2, 1), q(4, 1)]));
        assert_eq!(p.pigeonhole_interval_cf, Some([q(-3, 4), q(5, 2)]));
        assert_eq!(p.analog_worst_width_cf, Some(q(11, 4)));
        let best = p.optimal.as_ref().unwrap();
        assert_eq!(best.cuts_cf, vec![q(1, 16), q(7, 8), q(27, 16)]);
        assert_eq!(best.worst_width_cf, q(57, 16));
        assert_eq!(p.uniform.unwrap().worst_width_cf, q(17, 4));
        assert_eq!(p.deadline_worst_width_cf, Some(q(57, 16)));
    }

    // Independent world enumerator: use the original three segment constraints
    // and signed raw noise. Enumerate all cut locations on a sixth-unit grid,
    // including the exact analytical optimum in these integer-data cases.
    #[test]
    fn exact_extrema_witnesses_and_minimax_vs_all_grid_cuts() {
        for (a, h, c, zl, zr, el, er) in [
            (3_i64, 1_i64, 4_i64, -2_i64, 0_i64, -1_i64, 0_i64),
            (4, 1, 3, -1, 1, 1, 1),
            (4, 1, 3, 1, -1, -2, -1),
            (3, 2, 2, 0, 1, 0, 1),
            (0, 1, 3, 3, 2, -1, 1),
            (1, 2, 2, -4, 1, 0, 0),
            (2, 1, 1, 2, 0, 1, 2),
            (6, 1, 1, 0, -3, 0, 0),
            (1, 1, 2, -1, -3, -2, 2),
            (2, 1, 4, -2, -1, 0, 0),
        ] {
            let ts = [0., a as f64, (a + h) as f64, (a + h + c) as f64];
            let mut worlds = Vec::new();
            for x in (zl - a) * 6..=(zl + a) * 6 {
                for t in (x - 6 * h).max((zr - c) * 6)..=(x + 6 * h).min((zr + c) * 6) {
                    for e in el * 6..=er * 6 {
                        worlds.push((x, t, x + e));
                    }
                }
            }
            let ymin = worlds.iter().map(|w| w.2).min().unwrap();
            let ymax = worlds.iter().map(|w| w.2).max().unwrap();
            let mut by_y = vec![(i64::MAX, i64::MIN); (ymax - ymin + 1) as usize];
            for &(_, t, y) in &worlds {
                let s = &mut by_y[(y - ymin) as usize];
                s.0 = s.0.min(t);
                s.1 = s.1.max(t);
            }
            let mut widths = vec![vec![0; by_y.len()]; by_y.len()];
            for (i, row) in widths.iter_mut().enumerate() {
                let (mut lo, mut hi) = (i64::MAX, i64::MIN);
                for j in i..by_y.len() {
                    lo = lo.min(by_y[j].0);
                    hi = hi.max(by_y[j].1);
                    row[j] = hi - lo;
                }
            }
            for bins in 1..=3 {
                let p = plan_pinned_forecast_adc(
                    ts,
                    [zl as f64, zr as f64],
                    1.,
                    [el as f64, er as f64],
                    bins,
                    0.,
                    a as f64,
                    true,
                    true,
                )
                .unwrap();
                let end = by_y.len() - 1;
                let mut grid_best = widths[0][end];
                if bins == 2 {
                    for j in 0..=end {
                        grid_best = grid_best.min(widths[0][j].max(widths[j][end]));
                    }
                } else if bins == 3 {
                    for i in 0..=end {
                        for j in i..=end {
                            grid_best =
                                grid_best.min(widths[0][i].max(widths[i][j]).max(widths[j][end]));
                        }
                    }
                }
                assert_eq!(
                    sixth(&p.optimal.as_ref().unwrap().worst_width_cf),
                    grid_best
                );
                let analog = by_y.iter().map(|(lo, hi)| hi - lo).max().unwrap();
                assert_eq!(sixth(p.analog_worst_width_cf.as_ref().unwrap()), analog);
                let w = p.analog_witnesses_cf.unwrap();
                assert_eq!(w[0][2], w[1][2]);
                for witness in &w {
                    let [x, t, y] = witness.clone().map(|v| sixth(&v));
                    assert!(worlds.contains(&(x, t, y)));
                }
                for report in [p.optimal.unwrap(), p.uniform.unwrap()] {
                    let cuts: Vec<_> = report.cuts_cf.iter().map(sixth).collect();
                    for sec in report.sections {
                        let hits = |y| {
                            (sec.code == 0 || cuts[sec.code - 1] <= y)
                                && (sec.code == bins - 1 || y <= cuts[sec.code])
                        };
                        let raw: Vec<_> = worlds.iter().filter(|w| hits(w.2)).copied().collect();
                        if raw.is_empty() {
                            assert!(sec.target_range_cf.is_none());
                            continue;
                        }
                        let lo = raw.iter().map(|w| w.1).min().unwrap();
                        let hi = raw.iter().map(|w| w.1).max().unwrap();
                        assert_eq!(sec.target_range_cf.unwrap().map(|v| sixth(&v)), [lo, hi]);
                        for (side, w) in sec.witnesses_cf.unwrap().into_iter().enumerate() {
                            let [x, t, y] = w.map(|v| sixth(&v));
                            assert!(raw.contains(&(x, t, y)));
                            assert_eq!(t, [lo, hi][side]);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn raw_orientation_deadline_and_missing_receipt() {
        let p = plan_pinned_forecast_adc(
            [2., 2.75, 3., 4.],
            [2., 3.],
            1.,
            [-0.0625, 0.0625],
            2,
            2.,
            2.875,
            true,
            false,
        )
        .unwrap();
        assert_eq!(p.deadline_worst_width_cf, Some(q(1, 1)));
        let o = p.optimal.as_ref().unwrap();
        assert_eq!(o.cuts_cf, vec![q(5, 2)]); // raw signal; NOT the normalized deficit cut 1/4
        assert_eq!(o.worst_width_cf, q(13, 16));
        assert_eq!(o.sections[0].target_range_cf, Some([q(2, 1), q(45, 16)]));
        assert_eq!(
            p.target_for_code(Some(0), true).unwrap(),
            o.sections[0].target_range_cf
        );
        assert_eq!(
            p.target_for_code(Some(99), false).unwrap(),
            p.cold_target_cf
        );
        assert_eq!(p.target_for_code(None, true).unwrap(), p.cold_target_cf);
        assert!(p.target_for_code(Some(99), true).is_err());
    }
    #[test]
    fn degenerate_bridge_refuses_infeasible_pins_and_invalid_clocks() {
        let ti = [0., 1., 2., 3.];
        let eval = |pins, rate, e, b, dt, it, qual| {
            plan_pinned_forecast_adc(ti, pins, rate, e, b, dt, it, qual, true)
        };
        let p = eval([2., 2.], 0., [-1., 2.], 4, 0., 1.5, true).unwrap();
        assert_eq!(p.analog_worst_width_cf, Some(q(0, 1)));
        assert_eq!(p.optimal, p.uniform);
        let raw_noise = &p.uniform.as_ref().unwrap();
        assert_eq!(raw_noise.cut_basis, "UNIFORM_NOISE_ONLY_RAW_SUPPORT");
        assert_eq!(raw_noise.cuts_cf, vec![q(7, 4), q(5, 2), q(13, 4)]);
        let exact = eval([2., 2.], 0., [1., 1.], 4, 0., 1.5, true).unwrap();
        let fixed = exact.optimal.as_ref().unwrap();
        assert_eq!(fixed.cut_basis, "SINGLE_RAW_LEVEL_OTHER_CODES_UNREACHABLE");
        assert_eq!(fixed.cuts_cf, vec![q(4, 1), q(5, 1), q(6, 1)]);
        assert!(fixed.sections[0].witnesses_cf.is_some());
        assert!(fixed.sections[1..].iter().all(|s| s.witnesses_cf.is_none()));
        assert!(exact.target_for_code(Some(2), true).is_err());
        let p = eval([2., 3.], 0., [0., 0.], 2, 0., 1.5, true).unwrap();
        assert_eq!(p.status, "HOLD_INFEASIBLE_PINS");
        assert!(p.optimal.is_none());
        let p = eval([0., 1.], 1., [0., 0.], 2, 0., 1.5, false).unwrap();
        assert_eq!(p.status, "HOLD_UNQUALIFIED");
        assert!(p.target_for_code(Some(0), true).unwrap().is_none());
        for (rate, e, k, dt, it) in [
            (1., [1., 0.], 1, 0., 1.),
            (-1., [0., 0.], 1, 0., 1.),
            (1., [0., 0.], 0, 0., 1.),
            (1., [0., 0.], 65, 0., 1.),
            (1., [0., 0.], 1, 1.001, 1.5),
            (1., [0., 0.], 1, 1., 0.5),
            (1., [0., 0.], 1, 1., 2.),
            (f64::INFINITY, [0., 0.], 1, 0., 1.),
        ] {
            assert!(eval([0., 0.], rate, e, k, dt, it, true).is_err());
        }
    }
}
