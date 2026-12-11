//! Sharp paired-current contrast through a certified finite drift horizon.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

#[derive(Clone, Copy)]
pub struct Anchor {
    pub tick: i64,
    pub drift: Fraction,
    pub error: Fraction,
}

#[derive(Clone, Copy)]
pub struct Channel {
    pub center: Fraction,
    pub slope_per_tick: Fraction,
    pub jitter_ticks: Band,
}

pub struct Witness {
    pub common_phase_cf: Exact,
    pub channel_jitter_cf: [Exact; 2],
    pub anchor_true_drift_cf: [Exact; 2],
    pub drift_second_derivative_cf: Exact,
    pub channel_current_at_clock_offset_cf: [Exact; 2],
    pub future_differential_drift_cf: Exact,
    pub contrast_cf: Exact,
}

pub struct Forecast {
    pub contrast_cf: [Exact; 2],
    pub differential_drift_cf: [Exact; 2],
    pub local_clock_and_current_contrast_cf: [Exact; 2],
    pub decision: &'static str,
    pub endpoint_witnesses: [Witness; 2],
}

fn endpoints(c: &Rat, support: &[Rat; 2], upper: bool) -> Rat {
    support[usize::from(upper == (*c >= Rat::from_i64(0)))].clone()
}

pub fn forecast(
    anchors: [Anchor; 2],
    target: i64,
    channels: [Channel; 2],
    phase: Band,
    curvature: Fraction,
    threshold: Fraction,
) -> Result<Forecast, &'static str> {
    let r = Rat::from_i64;
    let [t0, t1] = anchors.map(|a| r(a.tick));
    let t = r(target);
    if !(t0 < t1 && t1 < t) {
        return Err("require distinct observed repeat coordinates strictly before the target");
    }
    let k = f(curvature)?;
    let h = f(threshold)?;
    let e = [f(anchors[0].error)?, f(anchors[1].error)?];
    if k < r(0) || e.iter().any(|x| *x < r(0)) {
        return Err("nonnegative anchor error and curvature magnitude required");
    }
    let a = [f(anchors[0].drift)?, f(anchors[1].drift)?];
    let center = [f(channels[0].center)?, f(channels[1].center)?];
    let slope = [
        f(channels[0].slope_per_tick)?,
        f(channels[1].slope_per_tick)?,
    ];
    let phase = band(phase)?;
    let jitter = [
        band(channels[0].jitter_ticks)?,
        band(channels[1].jitter_ticks)?,
    ];
    let w = [t1.sub(&t).div(&t1.sub(&t0)), t.sub(&t0).div(&t1.sub(&t0))];
    let product_half = t.sub(&t0).mul(&t.sub(&t1)).div(&r(2));
    let make = |upper: bool| {
        let ph = endpoints(&slope[1].sub(&slope[0]), &phase, upper);
        let j = [
            endpoints(&r(0).sub(&slope[0]), &jitter[0], upper),
            endpoints(&slope[1], &jitter[1], upper),
        ];
        let current = [
            center[0].add(&slope[0].mul(&ph.add(&j[0]))),
            center[1].add(&slope[1].mul(&ph.add(&j[1]))),
        ];
        let a0 = a[0].add(&endpoints(&w[0], &[r(0).sub(&e[0]), e[0].clone()], upper));
        let a1 = a[1].add(&endpoints(&w[1], &[r(0).sub(&e[1]), e[1].clone()], upper));
        let quad = if upper { k.clone() } else { r(0).sub(&k) };
        let drift = w[0]
            .mul(&a0)
            .add(&w[1].mul(&a1))
            .add(&quad.mul(&product_half));
        let local = current[1].sub(&current[0]);
        let total = local.add(&drift);
        let witness = Witness {
            common_phase_cf: cf(&ph),
            channel_jitter_cf: [cf(&j[0]), cf(&j[1])],
            anchor_true_drift_cf: [cf(&a0), cf(&a1)],
            drift_second_derivative_cf: cf(&quad),
            channel_current_at_clock_offset_cf: [cf(&current[0]), cf(&current[1])],
            future_differential_drift_cf: cf(&drift),
            contrast_cf: cf(&total),
        };
        (total, drift, local, witness)
    };
    let (lo, dl, cl, wl) = make(false);
    let (hi, dh, ch, wh) = make(true);
    let decision = if lo > h {
        "above"
    } else if hi < h {
        "below"
    } else {
        "indeterminate"
    };
    Ok(Forecast {
        contrast_cf: [cf(&lo), cf(&hi)],
        differential_drift_cf: [cf(&dl), cf(&dh)],
        local_clock_and_current_contrast_cf: [cf(&cl), cf(&ch)],
        decision,
        endpoint_witnesses: [wl, wh],
    })
}
