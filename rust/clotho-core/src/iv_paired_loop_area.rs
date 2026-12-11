//! Forecast the signed trapezoidal area of a complete, ordered paired-report curve.
//! An exact polygon couples one registered history amplitude to one affine clock
//! drift. Only attained prefix reports enter; the pending epoch may translate
//! by one common, bounded clock shift. No row is fitted to the future suffix.
use crate::{
    iv_affine_gain_target::{band, enc, q, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::clip_closed,
};
use std::cmp::Ordering;

type P = [Rat; 2];
fn z() -> Rat {
    Rat::from_i64(0)
}
fn neg(x: &Rat) -> Rat {
    z().sub(x)
}

pub struct Knot {
    pub voltage: Fraction,
    pub template: Fraction,
    pub first_tick: i64,
    pub second_tick: i64,
    /// Signed report difference minus the noiseless registered model at this knot.
    pub error: Band,
}
pub struct Prefix {
    pub received_tick: i64,
    pub reported_difference: Fraction,
}
pub struct Registration {
    pub amplitude: Band,
    pub drift_per_tick: Band,
    /// Endpoints of one continuous translation of ALL pending H2 timestamps.
    pub future_shift_ticks: [i64; 2],
    pub registration_tick: i64,
    pub issue_tick: i64,
}
pub struct Witness {
    pub amplitude_cf: Exact,
    pub drift_per_tick_cf: Exact,
    pub future_shift_tick: i64,
    pub errors_cf: Vec<Exact>,
    pub curve_cf: Vec<Exact>,
    pub area_cf: Exact,
}
pub struct Prediction {
    pub weights_cf: Vec<Exact>,
    pub knot_reports_cf: Vec<[Exact; 2]>,
    pub clean_area_cf: [Exact; 2],
    pub report_area_cf: [Exact; 2],
    pub independent_clock_area_cf: [Exact; 2],
    pub independent_knots_area_cf: [Exact; 2],
    pub endpoint_witnesses: [Witness; 2],
}
pub enum Outcome {
    Hold(&'static str),
    IncompatiblePrefix,
    Predicted(Box<Prediction>),
}

/// Check clocks/counts before decoding report payloads. A frozen schedule is
/// not an attained future timestamp; the forecast is conditional on compliance.
pub fn clocks(
    knots: &[(i64, i64)],
    receipts: &[i64],
    r: &Registration,
) -> Result<Option<&'static str>, &'static str> {
    let (n, k) = (knots.len(), receipts.len());
    if !(5..=128).contains(&n) || k >= n || k > 32 {
        return Err(
            "need 5..128 complete knots, at most 32 received prefix knots and a nonempty suffix",
        );
    }
    let [lo, hi] = r.future_shift_ticks;
    if lo > hi {
        return Err("reversed future epoch shift");
    }
    if knots
        .iter()
        .enumerate()
        .any(|(i, &(a, b))| a >= b || (i > 0 && (a <= knots[i - 1].0 || b <= knots[i - 1].1)))
        || knots[n - 1].0 >= knots[0].1
    {
        return Ok(Some("two_nonoverlapping_ordered_histories_required"));
    }
    if r.registration_tick >= knots[0].0 || r.registration_tick >= r.issue_tick {
        return Ok(Some("protocol_not_registered_before_acquisition"));
    }
    if knots[n - 1].0 >= r.issue_tick {
        return Ok(Some("first_history_incomplete_before_issue"));
    }
    for (i, &receipt) in receipts.iter().enumerate() {
        if receipt < knots[i].1 || receipt >= r.issue_tick {
            return Ok(Some("prefix_receipt_not_available_strictly_before_issue"));
        }
    }
    for &(_, b) in &knots[k..] {
        let emin = b
            .checked_add(lo)
            .ok_or("shifted time outside supported clock")?;
        b.checked_add(hi)
            .ok_or("shifted time outside supported clock")?;
        if emin <= r.issue_tick {
            return Ok(Some("pending_epoch_not_strictly_future"));
        }
    }
    Ok(None)
}
fn update(old: &mut Option<P>, x: &Rat) {
    if let Some(b) = old {
        if x < &b[0] {
            b[0] = x.clone();
        }
        if x > &b[1] {
            b[1] = x.clone();
        }
    } else {
        *old = Some([x.clone(), x.clone()]);
    }
}
fn dot(w: &[Rat], y: &[Rat]) -> Rat {
    w.iter().zip(y).fold(z(), |t, (a, b)| t.add(&a.mul(b)))
}
/// Lower (upper) endpoint of signed contributions by choosing the matching
/// side. At a zero coefficient either endpoint attains the same result.
fn side(w: &Rat, upper: bool) -> usize {
    usize::from(if w.sign() == Ordering::Less {
        !upper
    } else {
        upper
    })
}

pub fn predict(
    r: &Registration,
    knots: &[Knot],
    prefix: &[Prefix],
) -> Result<Outcome, &'static str> {
    let k = prefix.len();
    let times: Vec<_> = knots
        .iter()
        .map(|row| (row.first_tick, row.second_tick))
        .collect();
    let receipts: Vec<_> = prefix.iter().map(|p| p.received_tick).collect();
    if let Some(reason) = clocks(&times, &receipts, r)? {
        return Ok(Outcome::Hold(reason));
    }
    let v: Vec<_> = knots
        .iter()
        .map(|row| q(row.voltage))
        .collect::<Result<_, _>>()?;
    if v[0] != v[v.len() - 1] || !v.iter().any(|x| x < &z()) || !v.iter().any(|x| x > &z()) {
        return Ok(Outcome::Hold(
            "matched_closed_bipolar_voltage_path_required",
        ));
    }
    let s: Vec<_> = knots
        .iter()
        .map(|row| q(row.template))
        .collect::<Result<_, _>>()?;
    let e: Vec<_> = knots
        .iter()
        .map(|row| band(row.error))
        .collect::<Result<_, _>>()?;
    let d: Vec<_> = prefix
        .iter()
        .map(|row| q(row.reported_difference))
        .collect::<Result<_, _>>()?;
    let t: Vec<_> = times
        .iter()
        .map(|&(a, b)| Rat::from_i64(b).sub(&Rat::from_i64(a)))
        .collect();
    let [a0, a1] = band(r.amplitude)?;
    let beta = band(r.drift_per_tick)?;
    let mut poly = vec![
        [a0.clone(), beta[0].clone()],
        [a1.clone(), beta[0].clone()],
        [a1, beta[1].clone()],
        [a0, beta[1].clone()],
    ];
    let bounds: Vec<_> = (0..k)
        .map(|i| [d[i].sub(&e[i][1]), d[i].sub(&e[i][0])])
        .collect();
    for i in 0..k {
        poly = clip_closed(&poly, &s[i], &t[i], &bounds[i][1]);
        poly = clip_closed(&poly, &neg(&s[i]), &neg(&t[i]), &neg(&bounds[i][0]));
        if poly.is_empty() {
            return Ok(Outcome::IncompatiblePrefix);
        }
    }
    let n = v.len();
    // Endpoint presentations of the closed loop can have different currents;
    // keep both. W folds the two endpoints of each acquired voltage chord.
    let two = Rat::from_i64(2);
    let w: Vec<_> = (0..n)
        .map(|i| v[(i + 1).min(n - 1)].sub(&v[i.saturating_sub(1)]).div(&two))
        .collect();
    let hs = dot(&w, &s);
    let mut clean = None;
    let mut total: [Option<(Rat, P, i64)>; 2] = [None, None];
    let mut per: Vec<Option<P>> = vec![None; n];
    for p in &poly {
        update(&mut clean, &hs.mul(&p[0]));
        for shift in r.future_shift_ticks {
            let dt = Rat::from_i64(shift);
            let mut endpoints = [dot(&w[..k], &d), dot(&w[..k], &d)];
            for i in k..n {
                let center = s[i].mul(&p[0]).add(&t[i].add(&dt).mul(&p[1]));
                for j in 0..2 {
                    update(&mut per[i], &center.add(&e[i][j]));
                    endpoints[j] =
                        endpoints[j].add(&w[i].mul(&center.add(&e[i][side(&w[i], j == 1)])));
                }
            }
            for (j, val) in endpoints.into_iter().enumerate() {
                if total[j].as_ref().map_or(
                    true,
                    |(best, _, _)| if j == 0 { val < *best } else { val > *best },
                ) {
                    total[j] = Some((val, p.clone(), shift));
                }
            }
        }
    }
    for i in 0..k {
        per[i] = Some([d[i].clone(), d[i].clone()]);
    }
    let per: Vec<_> = per
        .into_iter()
        .map(|b| b.expect("bounded polygon"))
        .collect();
    let marginal = [false, true].map(|upper| {
        w.iter()
            .zip(&per)
            .fold(z(), |old, (wt, b)| old.add(&wt.mul(&b[side(wt, upper)])))
    });
    // Isolate timing alone: retain ONE amplitude, ONE epoch shift and all
    // prefix constraints, but lend each pending knot its own compatible slope.
    // At fixed amplitude, every vertical slope interval follows by division
    // by t_i>0. Its endpoint envelopes are linear between polygon-vertex
    // amplitudes. With fixed signs of all shifted t_i, extrema need only those
    // breakpoints and the two common shift endpoints.
    let mut clk = None;
    for p in &poly {
        let a = &p[0];
        let mut b = beta.clone();
        for i in 0..k {
            let u = s[i].mul(a);
            b[0] = b[0].clone().max(bounds[i][0].sub(&u).div(&t[i]));
            b[1] = b[1].clone().min(bounds[i][1].sub(&u).div(&t[i]));
        }
        for shift in r.future_shift_ticks {
            let dt = Rat::from_i64(shift);
            for upper in [false, true] {
                let val = (k..n).fold(dot(&w[..k], &d), |old, i| {
                    let j = side(&w[i], upper);
                    let x = s[i].mul(a).add(&t[i].add(&dt).mul(&b[j])).add(&e[i][j]);
                    old.add(&w[i].mul(&x))
                });
                update(&mut clk, &val);
            }
        }
    }
    let endpoints = total.map(|v| v.expect("compact nonempty polygon"));
    let report_area_cf = [cf(&endpoints[0].0), cf(&endpoints[1].0)];
    let endpoint_witnesses = std::array::from_fn(|j| {
        let (area, p, shift) = &endpoints[j];
        let dt = Rat::from_i64(*shift);
        let mut errors = Vec::with_capacity(n);
        let mut curve = Vec::with_capacity(n);
        for i in 0..n {
            let time = if i < k { t[i].clone() } else { t[i].add(&dt) };
            let model = p[0].mul(&s[i]).add(&p[1].mul(&time));
            let err = if i < k {
                d[i].sub(&model)
            } else {
                e[i][side(&w[i], j == 1)].clone()
            };
            assert!(
                err >= e[i][0] && err <= e[i][1],
                "witness violates signed box"
            );
            curve.push(model.add(&err));
            errors.push(cf(&err));
        }
        assert!(dot(&w, &curve) == *area, "endpoint replay mismatch");
        Witness {
            amplitude_cf: cf(&p[0]),
            drift_per_tick_cf: cf(&p[1]),
            future_shift_tick: *shift,
            errors_cf: errors,
            curve_cf: curve.iter().map(cf).collect(),
            area_cf: cf(area),
        }
    });
    Ok(Outcome::Predicted(Box::new(Prediction {
        weights_cf: w.iter().map(cf).collect(),
        knot_reports_cf: per.iter().map(enc).collect(),
        clean_area_cf: enc(&clean.unwrap()),
        report_area_cf,
        independent_clock_area_cf: enc(&clk.unwrap()),
        independent_knots_area_cf: enc(&marginal),
        endpoint_witnesses,
    })))
}
