//! Train-only matched-four-corner signed current contrasts on a complete
//! acquisition roster. Geometry metadata and numerical current-error budgets
//! are caller-supplied, not independently validated by this predictor.
use crate::iv_factorial_additive::{predict_held_factorial_corner, FactorialPrediction};
use std::collections::{BTreeSet, HashSet};

pub const FACTORIAL_MAX_KNOTS: usize = 4096;

#[derive(Debug,Clone,PartialEq)]
pub struct FactorialKnot {
    pub branch: String,
    pub voltage_v: f64,
    pub currents_a: [Option<f64>;4],
    pub errors_a: [Option<f64>;4],
}

#[derive(Debug,Clone,Copy,PartialEq)]
pub struct FactorialControl {
    pub source_cell: usize,
    pub center_a: f64,
    pub radius_a: f64,
}

#[derive(Debug,Clone,Copy,PartialEq)]
pub struct FactorialKnotPrediction {
    pub additive: FactorialPrediction,
    pub area_only: FactorialControl,
    pub perimeter_only: FactorialControl,
}

/// Exact roster order is acquisition order, not voltage sorting. Each
/// physical contrast needs one declared corner held out over the whole curve.
pub fn predict_factorial_curve(held_cell:usize,knots:&[FactorialKnot])
    -> Result<Vec<FactorialKnotPrediction>,String>
{
    if held_cell>=4 || !(1..=FACTORIAL_MAX_KNOTS).contains(&knots.len()) {
        return Err("Invalid factorial holdout cell or curve size".into());
    }
    let mut seen=BTreeSet::new();
    let mut prior="";
    let mut voltages=HashSet::new();
    knots.iter().map(|k| {
        if k.branch.trim().is_empty() || k.branch.len()>128 || !k.voltage_v.is_finite() {
            return Err("Invalid branch label or voltage in factorial curve".into());
        }
        if k.branch!=prior {
            prior=&k.branch;
            if !seen.insert(prior) { return Err("Factorial branches must be contiguous".into()); }
            voltages.clear();
        }
        if !voltages.insert(if k.voltage_v==0.0 {0} else {k.voltage_v.to_bits()}) {
            return Err("Duplicate signed-knot voltage within a factorial branch".into());
        }
        if k.currents_a[held_cell].is_some() || k.errors_a[held_cell].is_some() {
            return Err("Held factorial corner must have no current or error in any training knot".into());
        }
        let additive=predict_held_factorial_corner(k.currents_a,k.errors_a)?;
        let control=|source_cell:usize| -> Result<FactorialControl,String> {
            Ok(FactorialControl{source_cell, center_a:k.currents_a[source_cell].ok_or("Missing control current")?,
                radius_a:k.errors_a[source_cell].ok_or("Missing control error")?})
        };
        Ok(FactorialKnotPrediction { additive, area_only:control(held_cell ^ 1)?,
            perimeter_only:control(held_cell ^ 2)? })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn k(b:&str,v:f64,i:[Option<f64>;4])->FactorialKnot {
        FactorialKnot{branch:b.into(),voltage_v:v,currents_a:i,errors_a:i.map(|x|x.map(|_|0.125))}
    }

    #[test]
    fn all_held_corners_use_same_information_and_distinct_factor_controls() {
        for held in 0..4 {
            let mut i=[Some(1.),Some(3.),Some(6.),Some(8.)];
            let expected=i[held].take().unwrap();
            let out=predict_factorial_curve(held,&[k("u",0.1,i)]).unwrap()[0];
            assert_eq!(out.additive.center_a,expected);
            assert_eq!(out.additive.radius_a,0.375);
            assert_eq!(out.area_only.source_cell,held^1);
            assert_eq!(out.perimeter_only.source_cell,held^2);
            assert_eq!(out.area_only.center_a,i[held^1].unwrap());
            assert_eq!(out.perimeter_only.center_a,i[held^2].unwrap());
        }
    }

    #[test]
    fn full_signed_curve_keeps_scan_order_and_rejects_target_leakage() {
        let a=k("u",0.3,[Some(-2.),Some(-4.),Some(-8.),None]);
        let b=k("u",0.1,[Some(1.),Some(3.),Some(6.),None]);
        let r=predict_factorial_curve(3,&[a.clone(),b.clone()]).unwrap();
        assert_eq!([r[0].additive.center_a,r[1].additive.center_a],[-10.,8.]);
        let mut leaked=b.clone();
        leaked.errors_a[3]=Some(0.);
        assert!(predict_factorial_curve(3,&[a.clone(),leaked]).is_err());
        assert!(predict_factorial_curve(3,&[a.clone(),a]).is_err());
        assert!(predict_factorial_curve(1,&[b]).is_err());
    }
}
