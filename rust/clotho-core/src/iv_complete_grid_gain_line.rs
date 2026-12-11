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
    if !gain.iter().all(|x| x.is_finite())
        || gain[0] <= 0.
        || gain[0] > gain[1]
        || reference >= s.scalers.len()
        || x.len() != s.scalers.len()
        || x.iter().any(|x| !x.is_finite())
    {
        return Err("invalid positive gain band, reference coordinate or feature vector");
    }
    Model::restore(s.clone()).map_err(|_| "invalid restored complete-grid model")?;
    let f = Rat::from_f64;
    let g = gain.map(f);
    let mut intercepts = Vec::with_capacity(x.len());
    let mut transformed_reference_slope = None;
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
            transformed_reference_slope = Some(f(*v).div(&m).div(&d));
        }
    }
    let q = transformed_reference_slope.unwrap();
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
            let slope = scale.mul(&f(h.coefficients[reference])).mul(&q);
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
