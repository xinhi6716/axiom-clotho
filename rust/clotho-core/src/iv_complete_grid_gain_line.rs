//! Algebraic affine lift of a qualified one-feature gain, retaining a common
//! scalar across all fitted signed knots. All input f64 values mean dyadics.
use crate::iv_complete_grid_ridge::{Model, Summary};
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

#[derive(Debug)]
pub struct Lift {
    pub zero_base: Exact,
    pub shared_slope: Exact,
    /// [at qualified lower gain, at qualified upper gain], not sorted.
    pub endpoints: [Exact; 2],
    pub support_binary64: [Option<f64>; 2],
}
pub fn lift(
    s: &Summary,
    x: &[f64],
    reference: usize,
    gain: [f64; 2],
) -> Result<Vec<Lift>, &'static str> {
    let invalid = "invalid positive gain band, reference coordinate or feature vector";
    let g = checked_gain(gain).map_err(|_| invalid)?;
    let heads = affine_heads(s, x, reference).map_err(|e| {
        if e == "invalid reference coordinate or feature vector" {
            invalid
        } else {
            e
        }
    })?;
    Ok(heads
        .into_iter()
        .map(|[base, slope, _]| {
            let l = base.add(&slope.mul(&g[0]));
            let r = base.add(&slope.mul(&g[1]));
            let [a, b] = if l <= r { [&l, &r] } else { [&r, &l] };
            Lift {
                zero_base: cf(&base),
                shared_slope: cf(&slope),
                endpoints: [cf(&l), cf(&r)],
                support_binary64: [a.bracket()[0], b.bracket()[1]],
            }
        })
        .collect())
}
fn checked_gain(gain: [f64; 2]) -> Result<[Rat; 2], &'static str> {
    if !gain.iter().all(|x| x.is_finite()) || gain[0] <= 0. || gain[0] > gain[1] {
        return Err("invalid positive gain band");
    }
    Ok(gain.map(Rat::from_f64))
}
fn affine_heads(s: &Summary, x: &[f64], reference: usize) -> Result<Vec<[Rat; 3]>, &'static str> {
    if reference >= s.scalers.len()
        || x.len() != s.scalers.len()
        || x.iter().any(|x| !x.is_finite())
    {
        return Err("invalid reference coordinate or feature vector");
    }
    Model::restore(s.clone()).map_err(|_| "invalid restored complete-grid model")?;
    let f = Rat::from_f64;
    let mut intercepts = Vec::with_capacity(x.len());
    let mut reference_denominator = None;
    for (j, (v, sc)) in x.iter().zip(&s.scalers).enumerate() {
        let base = if j == reference { 0. } else { *v };
        let m = f(sc.magnitude);
        let d = f(sc.deviation);
        intercepts.push(
            f(base)
                .sub(&f(sc.origin))
                .div(&m)
                .sub(&f(sc.mean_delta))
                .div(&d),
        );
        if j == reference {
            reference_denominator = Some(m.mul(&d));
        }
    }
    let d = reference_denominator.expect("validated reference index");
    Ok(s.heads
        .iter()
        .map(|h| {
            let c = h
                .coefficients
                .iter()
                .zip(&intercepts)
                .fold(f(h.intercept), |acc, (co, x)| acc.add(&f(*co).mul(x)));
            let scale = f(h.target_scaler.magnitude).mul(&f(h.target_scaler.deviation));
            let base = f(h.target_scaler.origin).add(&scale.mul(&c));
            let zero_slope = scale.mul(&f(h.coefficients[reference])).div(&d);
            let gain_slope = zero_slope.mul(&f(x[reference]));
            [base, gain_slope, zero_slope]
        })
        .collect())
}

#[derive(Debug)]
pub struct PlaneLift {
    pub affine_origin: Exact,
    pub gain_loading: Exact,
    pub zero_loading: Exact,
    pub corners: [Exact; 4],
    pub support_binary64: [Option<f64>; 2],
}
/// Replace one corrected feature by g*x+z. Every knot uses *the same* (g,z).
/// Exact corners witness coordinate bounds but arbitrary combinations of those
/// bounds need not be jointly attainable.
pub fn lift_plane(
    s: &Summary,
    x: &[f64],
    reference: usize,
    gain: [f64; 2],
    zero: [f64; 2],
) -> Result<Vec<PlaneLift>, &'static str> {
    let g = checked_gain(gain)?;
    if zero.iter().any(|x| !x.is_finite()) || zero[0] > zero[1] {
        return Err("invalid shared zero band");
    }
    let z = zero.map(Rat::from_f64);
    Ok(affine_heads(s, x, reference)?
        .into_iter()
        .map(|[base, m, b]| {
            let eval = |i: usize, j: usize| base.add(&m.mul(&g[i])).add(&b.mul(&z[j]));
            let corners = [eval(0, 0), eval(0, 1), eval(1, 0), eval(1, 1)];
            let lo = corners.iter().min().expect("four corners");
            let hi = corners.iter().max().expect("four corners");
            PlaneLift {
                affine_origin: cf(&base),
                gain_loading: cf(&m),
                zero_loading: cf(&b),
                corners: std::array::from_fn(|i| cf(&corners[i])),
                support_binary64: [lo.bracket()[0], hi.bracket()[1]],
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_ridge_at_multiple_gains_and_signed_order() {
        let x = vec![vec![-2., 3.], vec![0., 5.], vec![1., -1.], vec![4., 8.]];
        let y = vec![vec![-1., 1.], vec![0., 0.], vec![4., -4.], vec![8., -8.]];
        let m = Model::fit(&x, &y, 0.5).unwrap();
        for g in [0.5, 1., 2.] {
            let q = lift(&m.summary(), &[3., -0.5], 0, [g; 2]).unwrap();
            let v = m.predict(&[3. * g, -0.5]).unwrap();
            for (j, x) in q.iter().enumerate() {
                let [a, b] = x.support_binary64;
                assert!((a.unwrap() - v[j]).abs() < 1e-12);
                assert!((b.unwrap() - v[j]).abs() < 1e-12);
                assert_eq!(x.endpoints[0], x.endpoints[1]);
            }
        }
        let z = lift(&m.summary(), &[0., -0.5], 0, [1., 2.]).unwrap();
        assert!(z
            .iter()
            .all(|a| a.shared_slope == cf(&Rat::from_i64(0)) && a.endpoints[0] == a.endpoints[1]));
        assert!(lift(&m.summary(), &[0., -0.5], 0, [0., 2.]).is_err());
    }
    #[test]
    fn exact_slope_survives_large_offset_cancellation() {
        use crate::iv_complete_grid_ridge::Head;
        use crate::regression::{RidgeFeatureScalerSummary as F, RidgeTargetScalerSummary as T};
        let s = Summary {
            scalers: vec![F {
                origin: 0.,
                magnitude: 1.,
                mean_delta: 0.,
                deviation: 1.,
            }],
            heads: [1., -1.]
                .into_iter()
                .map(|c| Head {
                    coefficients: vec![c],
                    intercept: 0.,
                    target_scaler: T {
                        origin: 2_f64.powi(60),
                        magnitude: 1.,
                        deviation: 1.,
                    },
                })
                .collect(),
        };
        let q = lift(&s, &[1.], 0, [1., 2.]).unwrap();
        assert_eq!(q[0].shared_slope, cf(&Rat::from_i64(1)));
        assert_eq!(q[1].shared_slope, cf(&Rat::from_i64(-1)));
        assert_ne!(q[0].endpoints[0], q[0].endpoints[1]);
        let m = Model::restore(s).unwrap();
        assert_eq!(m.predict(&[1.]).unwrap(), m.predict(&[2.]).unwrap());
    }
}
