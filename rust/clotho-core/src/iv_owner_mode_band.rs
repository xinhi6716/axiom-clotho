//! Exact split-conformal scores over complete physical owners, not repeat rows.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn positive_scales(scales: &[Fraction]) -> Result<Vec<Rat>, &'static str> {
    if scales.is_empty() || scales.len() > 512 {
        return Err("unsupported complete-grid scale width");
    }
    let x = scales
        .iter()
        .copied()
        .map(f)
        .collect::<Result<Vec<_>, _>>()?;
    if x.iter().any(|t| *t <= n(0)) {
        return Err("point scales must be positive");
    }
    Ok(x)
}
fn measure(pred: &[f64], repeats: &[Vec<f64>], scales: &[Fraction]) -> Result<Rat, &'static str> {
    let s = positive_scales(scales)?;
    if pred.len() != s.len()
        || pred.iter().any(|x| !x.is_finite())
        || repeats.is_empty()
        || repeats.len() > 128
    {
        return Err("require one complete finite prediction and 1..128 complete observed repeats");
    }
    let p = pred.iter().map(|&x| Rat::from_f64(x)).collect::<Vec<_>>();
    let mut peak = n(0);
    for r in repeats {
        if r.len() != s.len() || r.iter().any(|x| !x.is_finite()) {
            return Err("incomplete or nonfinite owner repeat");
        }
        for ((&y, v), d) in r.iter().zip(&p).zip(&s) {
            let e = Rat::from_f64(y).sub(v);
            let a = if e < n(0) { n(0).sub(&e) } else { e }.div(d);
            if a > peak {
                peak = a;
            }
        }
    }
    Ok(peak)
}
pub fn score(
    pred: &[f64],
    repeats: &[Vec<f64>],
    scales: &[Fraction],
) -> Result<Exact, &'static str> {
    Ok(cf(&measure(pred, repeats, scales)?))
}
fn nonneg(x: &Exact) -> Result<Rat, &'static str> {
    if x.0 || x.1.is_empty() || x.1.len() > 4096 || x.1.iter().any(|t| t.len() > 4096) {
        return Err("invalid nonnegative continued fraction");
    }
    let r = decode_cf(&x.1).map_err(|_| "invalid rank continued fraction")?;
    if cf(&r) != *x {
        return Err("noncanonical score continued fraction");
    }
    Ok(r)
}
pub fn rank(scores: &[Exact], alpha: Fraction) -> Result<(usize, Option<Exact>), &'static str> {
    let [a, b] = alpha;
    if a <= 0 || a >= b || scores.len() > 4096 {
        return Err("require fraction 0<alpha<1 and <=4096 owners");
    }
    let mut v = scores.iter().map(nonneg).collect::<Result<Vec<_>, _>>()?;
    let k = ((scores.len() as i128 + 1) * (b - a) as i128 + (b - 1) as i128) / (b as i128);
    v.sort_unstable();
    Ok((k as usize, v.get(k as usize - 1).map(cf)))
}
pub fn bands(
    pred: &[f64],
    scales: &[Fraction],
    radius: &Exact,
) -> Result<Vec<[Exact; 2]>, &'static str> {
    let d = positive_scales(scales)?;
    let r = nonneg(radius)?;
    if pred.len() != d.len() || pred.iter().any(|x| !x.is_finite()) {
        return Err("incomplete or nonfinite prediction");
    }
    Ok(pred
        .iter()
        .zip(&d)
        .map(|(&x, s)| {
            let x = Rat::from_f64(x);
            let e = r.mul(s);
            [cf(&x.sub(&e)), cf(&x.add(&e))]
        })
        .collect())
}
pub fn covered(s: &Exact, r: &Exact) -> Result<bool, &'static str> {
    Ok(nonneg(s)? <= nonneg(r)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_cluster_and_missing_order_statistic() {
        let s = score(
            &[0.5, -1.],
            &[vec![0.5, -1.], vec![0.25, -3.]],
            &[[1, 2], [4, 1]],
        )
        .unwrap();
        assert_eq!(s, (false, vec!["0".into(), "10".into()]));
        assert_eq!(rank(&vec![s.clone(); 8], [1, 10]).unwrap(), (9, None));
        assert_eq!(
            rank(&vec![s.clone(); 9], [1, 10]).unwrap(),
            (9, Some(s.clone()))
        );
        assert!(covered(&s, &s).unwrap());
        assert!(score(&[0.5, -1.], &[vec![0.5]], &[[1, 2], [4, 1]]).is_err());
    }
}
