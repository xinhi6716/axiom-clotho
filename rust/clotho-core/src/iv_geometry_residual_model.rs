//! A four-arm geometry sensitivity model with a common train-only log midpoint.
use crate::{
    iv_geometry_residual::{fit_two_anchor_residual, predict_geometry_residual, GeometryResidual},
    iv_geometry_smooth::smooth_geometry_exponents,
};
use std::collections::BTreeSet;

pub const RESIDUAL_FLOOR_A: f64 = 1e-7;
pub const RESIDUAL_ARMS: [&str;4] = ["p1", "raw", "smooth", "half"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GeometryResidualKnot {
    Fallback { current_a: f64 },
    Model { fit: GeometryResidual, smooth_exponent: f64, half_exponent: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryResidualModel {
    pub branches: Vec<String>,
    pub knots: Vec<GeometryResidualKnot>,
}

fn validate_roster(branches:&[String], n:usize) -> Result<(),String> {
    if n == 0 || n != branches.len() || n > 4096 {
        return Err("Invalid geometry residual roster size".into());
    }
    let mut seen=BTreeSet::new(); let mut prev = "";
    for s in branches {
        if s.len() > 128 || s.trim().is_empty() || (s != prev && !seen.insert(s.as_str())) {
            return Err("Geometry residual branches must be nonblank contiguous runs".into());
        }
        prev = s;
    }
    Ok(())
}

impl GeometryResidualModel {
    /// No individual-device rows or held outcomes. Ordered branch knots and the
    /// two supplied training summaries must both be complete.
    pub fn fit(branches:Vec<String>, low_diameter:f64, high_diameter:f64,
        low_a:&[f64], high_a:&[f64]) -> Result<Self,String>
    {
        validate_roster(&branches, low_a.len())?;
        if high_a.len() != low_a.len() {
            return Err("Training anchors must cover the same signed branch grid".into());
        }
        let base:Vec<_> = low_a.iter().zip(high_a).map(|(&l,&h)|
            fit_two_anchor_residual(low_diameter,l,high_diameter,h,RESIDUAL_FLOOR_A)
        ).collect::<Result<_,_>>()?;
        let raw:Vec<_> = base.iter().map(|x| x.map(|f| f.exponent)).collect();
        let smooth = smooth_geometry_exponents(&branches,&raw,0.0)?;
        let half = smooth_geometry_exponents(&branches,&raw,0.5)?;
        let mut knots = Vec::with_capacity(base.len());
        for (i,x) in base.into_iter().enumerate() {
            knots.push(match (x,smooth[i],half[i]) {
                (Some(fit),Some(smooth_exponent),Some(half_exponent)) =>
                    GeometryResidualKnot::Model {fit,smooth_exponent,half_exponent},
                (None,None,None) => {
                    let sum = low_a[i] + high_a[i];
                    // Sum directly when representable so equal subnormals survive;
                    // only halve first when the sum overflows.
                    let current_a=if sum.is_finite(){0.5*sum}else{0.5*low_a[i]+0.5*high_a[i]};
                    GeometryResidualKnot::Fallback{current_a}
                },
                _ => return Err("Inconsistent geometry exponent support".into()),
            });
        }
        Ok(Self {branches,knots})
    }

    /// Apply saved coefficients only; every arm shares precisely the same
    /// midpoint and constant fallback. No choice among arms is learned here.
    pub fn predict(&self, diameter:f64) -> Result<[Vec<f64>;4],String> {
        validate_roster(&self.branches,self.knots.len())?;
        if !diameter.is_finite() || diameter <= 0.0 {
            return Err("Geometry residual query diameter must be finite and positive".into());
        }
        // A saved artifact cannot silently relabel arbitrary in-range exponents
        // as the fixed registered smooth/half arms. This checks metadata computed
        // from coefficients alone and never needs the original training anchors.
        let raw:Vec<_>=self.knots.iter().map(|k|match k {
            GeometryResidualKnot::Model{fit,..}=>Some(fit.exponent),
            GeometryResidualKnot::Fallback{..}=>None,
        }).collect();
        let smooth=smooth_geometry_exponents(&self.branches,&raw,0.0)?;
        let half=smooth_geometry_exponents(&self.branches,&raw,0.5)?;
        let mut output:[Vec<f64>;4]=std::array::from_fn(|_|Vec::with_capacity(self.knots.len()));
        for (i,knot) in self.knots.iter().enumerate() {
            let currents = match knot {
                GeometryResidualKnot::Fallback{current_a} if current_a.is_finite() => [*current_a;4],
                GeometryResidualKnot::Fallback{..} => return Err("Nonfinite saved fallback".into()),
                GeometryResidualKnot::Model{smooth_exponent,half_exponent,..}
                    if smooth[i]!=Some(*smooth_exponent)||half[i]!=Some(*half_exponent) =>
                    return Err("Saved geometry arm coefficients do not match the registered stencil".into()),
                GeometryResidualKnot::Model{fit,smooth_exponent,half_exponent} => [
                    predict_geometry_residual(fit,diameter,1.0)?,
                    predict_geometry_residual(fit,diameter,fit.exponent)?,
                    predict_geometry_residual(fit,diameter,*smooth_exponent)?,
                    predict_geometry_residual(fit,diameter,*half_exponent)?,
                ],
            };
            for (c,arm) in currents.into_iter().zip(&mut output) { arm.push(c); }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(x:&[&str])->Vec<String>{x.iter().map(|s|s.to_string()).collect()}

    #[test]
    fn all_arms_share_signed_midpoint_and_constant_fallback() {
        let model=GeometryResidualModel::fit(b(&["up","up","back","back"]),1.,4.,
            &[4e-6,1e-6,2e-6,-1e-6],&[4e-6,16e-6,-4e-6,-4e-6]).unwrap();
        let at_mid=model.predict(2.).unwrap();
        assert!(at_mid.windows(2).all(|v| v[0]==v[1]));
        for arm in model.predict(8.).unwrap() {
            assert_eq!(arm[2],-1e-6);
            assert!(arm[3]<0.);
        }
        assert!(model.predict(0.).is_err());
    }

    #[test]
    fn sharp_exponent_is_not_recovered_by_the_same_smoother() {
        let model=GeometryResidualModel::fit(b(&["up","up","up"]),1.,4.,
            &[4e-6,1e-6,4e-6],&[4e-6,16e-6,4e-6]).unwrap();
        let out=model.predict(8.).unwrap();
        assert!(out[1][1] > 32e-6 && out[2][1] < 32e-6 && out[3][1] < 32e-6);
    }

    #[test]
    fn fallback_retains_least_subnormal_and_survives_overflown_sum() {
        let tiny=f64::from_bits(1);
        let m=GeometryResidualModel::fit(b(&["a","a"]),1.,1.0+f64::EPSILON,
            &[tiny,f64::MAX],&[tiny,f64::MAX]).unwrap();
        for x in m.predict(2.).unwrap(){assert_eq!(x,[tiny,f64::MAX]);}
    }

    #[test]
    fn rejects_bad_knot_roster_and_nonfinite_saved_value() {
        assert!(GeometryResidualModel::fit(b(&["up","back","up"]),1.,4.,&[1.;3],&[2.;3]).is_err());
        assert!(GeometryResidualModel::fit(b(&["up"]),1.,4.,&[1.],&[]).is_err());
        let model=GeometryResidualModel {branches:b(&["up"]),
            knots:vec![GeometryResidualKnot::Fallback{current_a:f64::INFINITY}]};
        assert!(model.predict(2.).is_err());
    }
}
