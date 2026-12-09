//! Choose a four-read acquisition order *before* seeing any of the currents.
//! The settings, linear contrast weights, possible timestamps, and hard error
//! bounds are fixed by the caller. Every candidate puts the withheld setting
//! last and uses all settings once. A design bounds nuisance on this one
//! contrast; it neither predicts a current nor certifies a whole device model.
//!
//! Let w_j be the setting's weight and t_j its assigned acquisition time.
//! Voltage error at the qualified sense plane is
//! g V_j + a + b(t_j-t_0) + h(t_j) + e_j. The common g, initial slope b,
//! per-setting errors e_j, and residual curvature h'' have independent hard
//! bounds (a Cartesian nuisance class, not statistical independence). The
//! offset a is unrestricted, h(t_0)=h'(t_0)=0, h' is absolutely continuous,
//! and |h''|<=L almost everywhere. When sum(w)=0 the offset cancels exactly.
//! The sharp curvature contribution is L times the integral of |K(u)|,
//! K(u)=sum_j w_j (t_j-u)_+. Indeed, exchanging the finite sum and the
//! twice-integrated h'' gives the kernel; choosing h''=L sign(K) attains the
//! bound. K is affine between slots, so integrate opposite signs as TWO
//! triangles, never the absolute value of a cancelling trapezoid. Independent
//! coefficient/error signs attain their other contributions simultaneously.
//! The score is exact for this error class even when several scores round to
//! the same display. It need not rank actual prediction widths or errors.
//!
//! Equal-spaced ABBA linear-drift cancellation is classical (T. Doiron,
//! J. Res. NIST 98, 217, 1993). This selector allows general weights and
//! unequal spacing. It assumes an order-invariant state or equivalently reset
//! preparations, point readouts at attained timestamps, and achieved terminal
//! settings. Reordering a history-dependent sweep is not a qualified design.
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

fn zero() -> Rat { Rat::from_i64(0) }
fn abs(x: &Rat) -> Rat {
    if x.sign() == Ordering::Less { zero().sub(x) } else { x.clone() }
}
fn q(x: f64) -> Rat { Rat::from_f64(x) }
fn nonnegative(x: f64) -> bool { x.is_finite() && x >= 0.0 }
fn affordable_cmp(a: &Option<Rat>, b: &Option<Rat>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.cmp(b),
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
    }
}

/// Hard bounds in a common time/voltage coordinate system fixed before labels.
#[derive(Clone, Copy, Debug)]
pub struct OrderErrorBudget {
    /// None = unrestricted first derivative at the first acquisition time.
    pub initial_slope_abs: Option<f64>,
    /// Absolute upper bound on the second time derivative of common voltage drift.
    pub curvature_abs: f64,
    /// Fractional common gain applied to all four indicated terminal voltages.
    pub common_gain_abs: f64,
    /// Separate absolute error of each *setting*, not each permutation slot.
    pub setting_error_abs: [f64; 4],
}

/// These qualifications are from outside this selector. No observations or
/// labels are accepted to choose an acquisition order retrospectively.
#[derive(Clone, Copy, Debug)]
pub struct OrderQualifications {
    pub order_invariant_branch_or_matched_reset: bool,
    pub sense_plane_and_achieved_settings: bool,
    pub fixed_point_timing_and_valid_error_class: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderDesignStatus {
    Ranked,
    /// Some design rows are present but each contrast has unbounded nuisance.
    NoFiniteOrder,
    /// Missing physical/timing evidence or unsupported bank size.
    Hold,
}

/// Directed display of an exact rational. None on one side means overflow
/// *of its binary64 display*, not an unbounded mathematical result.
pub type OrderBracket = [Option<f64>; 2];

#[derive(Clone, Debug)]
pub struct OrderScore {
    pub grid: usize,
    /// Zero-based setting IDs in acquisition order, with the held ID last.
    pub order: [usize; 4],
    /// Signed coefficient of the common initial slope.
    pub time_moment: OrderBracket,
    /// Integral of |K| before multiplication by the curvature budget.
    pub curvature_factor: OrderBracket,
    /// None at the outer level means the model permits unbounded nuisance.
    pub worst_abs_error: Option<OrderBracket>,
    /// Exact minimizer, including all ties, never set for unbounded rows.
    pub is_minimizer: bool,
    exact: Option<Rat>,
}
impl OrderScore {
    /// For a separately justified positive nominal contrast margin, true iff
    /// this error class cannot erase it. Equality is not a strict certificate.
    /// False is not a proof the entire source/device packet can be realized.
    pub fn preserves_gap(&self, margin: f64) -> Result<bool, String> {
        if !margin.is_finite() || margin <= 0.0 {
            return Err("the independent contrast margin must be finite and positive".into());
        }
        Ok(self.exact.as_ref().is_some_and(|v| v < &q(margin)))
    }
}

#[derive(Clone, Debug)]
pub struct OrderDesign {
    pub status: OrderDesignStatus,
    pub reason: &'static str,
    /// Ascending by exact bound, unbounded last; grid/order only break
    /// presentation ties. All exact optimal rows are marked is_minimizer.
    pub ranked: Vec<OrderScore>,
}

fn kernel_area(t: &[Rat; 4], w: &[Rat; 4]) -> Rat {
    let k = std::array::from_fn::<_, 4, _>(|s| {
        (s + 1..4).fold(zero(), |a, j| a.add(&w[j].mul(&t[j].sub(&t[s]))))
    });
    let two = Rat::from_i64(2);
    (0..3).fold(zero(), |area, s| {
        let (left, right) = (abs(&k[s]), abs(&k[s + 1]));
        let sum = left.add(&right);
        let opposite = matches!((k[s].sign(), k[s + 1].sign()),
            (Ordering::Less, Ordering::Greater) | (Ordering::Greater, Ordering::Less));
        let double_mean = if opposite {
            // Relative time spent on each side of the zero is its endpoint
            // magnitude divided by their sum. sum is strictly positive.
            left.mul(&left).add(&right.mul(&right)).div(&sum)
        } else { sum };
        area.add(&t[s + 1].sub(&t[s]).mul(&double_mean).div(&two))
    })
}

/// Compare every allowed prefix permutation on every frozen time grid. Grids
/// must have equal first and last times (same total observation duration);
/// a single grid fixes all four slots. Invalid shape/numbers return Err;
/// missing qualifications yield Hold without a ranking. Different trajectories
/// of the same duration need not have the same settling cost or write energy.
pub fn rank_four_read_orders(
    settings_v: [f64; 4],
    contrast: [f64; 4],
    held_setting: usize,
    grids: &[[f64; 4]],
    budget: OrderErrorBudget,
    qualified: OrderQualifications,
) -> Result<OrderDesign, String> {
    if held_setting >= 4 || grids.is_empty() || !settings_v.iter().all(|v| v.is_finite())
        || !contrast.iter().all(|v| v.is_finite()) || contrast.iter().all(|v| *v == 0.0)
        || !nonnegative(budget.common_gain_abs) || !nonnegative(budget.curvature_abs)
        || !budget.setting_error_abs.iter().all(|v| nonnegative(*v))
        || budget.initial_slope_abs.is_some_and(|x| !nonnegative(x))
    { return Err("require four finite settings, nontrivial contrast, valid held setting, time grid and nonnegative hard budgets".into()); }
    let hold = |reason| Ok(OrderDesign { status: OrderDesignStatus::Hold, reason, ranked: vec![] });
    if grids.len() > 64 { return hold("time_grid_budget_exceeded"); }
    for (s, g) in grids.iter().enumerate() {
        if !g.iter().all(|v| v.is_finite()) || !g.windows(2).all(|p| p[0] < p[1])
            || g[0] != grids[0][0] || g[3] != grids[0][3] || grids[..s].contains(g)
        { return Err("time grids must be distinct, finite, strictly increasing, with identical first and last slots".into()); }
    }
    if !qualified.order_invariant_branch_or_matched_reset { return hold("order_invariant_state_not_qualified"); }
    if !qualified.sense_plane_and_achieved_settings { return hold("attained_terminal_sense_plane_not_qualified"); }
    if !qualified.fixed_point_timing_and_valid_error_class { return hold("attained_time_or_error_class_not_qualified"); }

    let weights = contrast.map(q);
    let offset_cancels = weights.iter().fold(zero(), |s, w| s.add(w)) == zero();
    let gain_coefficient = (0..4).fold(zero(), |s,j| s.add(&weights[j].mul(&q(settings_v[j]))));
    let fixed = (0..4).fold(abs(&gain_coefficient).mul(&q(budget.common_gain_abs)), |s,j| {
        s.add(&abs(&weights[j]).mul(&q(budget.setting_error_abs[j])))
    });
    let lambda = q(budget.curvature_abs);
    let slope = budget.initial_slope_abs.map(q);
    let mut ranked = Vec::with_capacity(6 * grids.len());
    for (grid, ts) in grids.iter().enumerate() {
        let t = ts.map(q);
        for i in 0..4 {
            for j in 0..4 {
                if i == held_setting || j == held_setting || i == j { continue; }
                let k = 6 - held_setting - i - j; // the remaining ID in 0+1+2+3
                let order = [i,j,k,held_setting];
                let w = order.map(|a| weights[a].clone());
                let moment = (0..4).fold(zero(), |s,n| s.add(&w[n].mul(&t[n].sub(&t[0]))));
                let curve = kernel_area(&t, &w);
                let bounded_slope_term = if moment == zero() {
                    Some(zero())
                } else { slope.as_ref().map(|b| b.mul(&abs(&moment))) };
                let exact = if !offset_cancels { None } else {
                    bounded_slope_term.map(|x| fixed.add(&x).add(&lambda.mul(&curve)))
                };
                ranked.push(OrderScore {
                    grid, order, time_moment: moment.bracket(), curvature_factor: curve.bracket(),
                    worst_abs_error: exact.as_ref().map(Rat::bracket), is_minimizer: false, exact,
                });
            }
        }
    }
    ranked.sort_by(|a,b| affordable_cmp(&a.exact, &b.exact).then_with(|| a.grid.cmp(&b.grid))
        .then_with(|| a.order.cmp(&b.order)));
    if let Some(best) = ranked.first().and_then(|s| s.exact.clone()) {
        for row in &mut ranked { row.is_minimizer = row.exact.as_ref() == Some(&best); }
        Ok(OrderDesign { status: OrderDesignStatus::Ranked, reason: "sharp_contrast_nuisance_bound", ranked })
    } else {
        Ok(OrderDesign { status: OrderDesignStatus::NoFiniteOrder,
            reason: if offset_cancels { "unrestricted_initial_slope_not_cancelled" }
                    else { "unrestricted_offset_not_cancelled" }, ranked })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: [f64;4] = [-1.0,1.0,-1.0,1.0];
    const V: [f64;4] = [10.0,14.0,19.0,22.0];
    fn all() -> OrderQualifications {
        OrderQualifications { order_invariant_branch_or_matched_reset:true,
            sense_plane_and_achieved_settings:true, fixed_point_timing_and_valid_error_class:true }
    }
    fn base() -> OrderErrorBudget {
        OrderErrorBudget { initial_slope_abs:None, curvature_abs:1.0,
            common_gain_abs:0.0, setting_error_abs:[0.0;4] }
    }
    fn eq(x:f64)->OrderBracket { [Some(x);2] }
    fn six(t:[f64;4], w:[f64;4], b:OrderErrorBudget)->OrderDesign {
        rank_four_read_orders(V,w,3,&[t],b,all()).unwrap()
    }

    #[test]
    fn gain_is_common_and_the_held_setting_is_always_last() {
        // |w.V| = 7, not the sum of absolute setting voltages; hard
        // setting errors contribute 10 regardless of acquisition order.
        let b=OrderErrorBudget { curvature_abs:1.0/16.0,common_gain_abs:0.125,
            setting_error_abs:[1.0,2.0,3.0,4.0],..base() };
        let s=six([0.,1.,2.,3.],W,b);
        assert_eq!(s.status,OrderDesignStatus::Ranked);
        assert_eq!(s.ranked.len(),6);
        assert!(s.ranked.iter().all(|r| r.order[3]==3));
        let best:Vec<_>=s.ranked.iter().filter(|r|r.is_minimizer).map(|r|r.order).collect();
        assert_eq!(best,[[1,0,2,3],[1,2,0,3]]);
        for r in &s.ranked[..2] {
            assert_eq!(r.time_moment,eq(0.0));
            assert_eq!(r.curvature_factor,eq(2.0));
            assert_eq!(r.worst_abs_error,Some(eq(11.0)));
            assert!(!r.preserves_gap(11.0).unwrap());
            assert!(r.preserves_gap(f64::from_bits(11.0f64.to_bits()+1)).unwrap());
        }
        for r in &s.ranked[2..] {
            assert!(r.worst_abs_error.is_none());
            assert!(!r.preserves_gap(f64::MAX).unwrap());
        }
        assert!(s.ranked[0].preserves_gap(0.0).is_err());
    }

    #[test]
    fn same_duration_mirror_design_can_improve_over_even_spacing() {
        let g=[[10.,12.,14.,16.],[10.,11.,15.,16.]];
        let s=rank_four_read_orders(V,W,3,&g,base(),all()).unwrap();
        assert_eq!(s.ranked.len(),12);
        for r in &s.ranked[0..2] {
            assert_eq!(r.grid,1); assert!(r.is_minimizer);
            assert_eq!(r.worst_abs_error,Some(eq(5.)));
        }
        for r in &s.ranked[2..4] {
            assert_eq!(r.grid,0); assert!(!r.is_minimizer);
            assert_eq!(r.worst_abs_error,Some(eq(8.)));
        }
        assert!(s.ranked[4..].iter().all(|r| r.worst_abs_error.is_none()));
        // Timestamps one ULP off symmetry do not cancel arbitrary slope.
        let unbal=six([0.,1.,f64::from_bits(5.0f64.to_bits()+1),6.],W,base());
        assert_eq!(unbal.status,OrderDesignStatus::NoFiniteOrder);
    }

    #[test]
    fn internal_kernel_reversal_beats_a_constant_acceleration_assumption() {
        // Kernel at the slots is [0,-2,1,0]. Integral |K|=1+5/6+1/2=7/3.
        let b=OrderErrorBudget { curvature_abs:3., ..base() };
        let s=six([0.,1.,2.,3.],[-2.,5.,-4.,1.],b);
        let row=s.ranked.iter().find(|r| r.order==[0,1,2,3]).unwrap();
        assert_eq!(row.curvature_factor,q(7.).div(&q(3.)).bracket());
        assert_eq!(row.worst_abs_error,Some(eq(7.)));
        assert!(!row.preserves_gap(7.).unwrap());
    }

    #[test]
    fn exact_ranking_not_a_comparison_of_pretty_printed_bounds() {
        let b=OrderErrorBudget { initial_slope_abs:Some(1.), curvature_abs:0.,
            setting_error_abs:[2.0f64.powi(100),0.,0.,0.], ..base() };
        let s=six([0.,1.,2.,4.],W,b);
        // Every displayed enclosure is identical. Exact order nevertheless
        // distinguishes offsets of 1, 3, and 5 above the same huge constant.
        assert!(s.ranked.iter().all(|r|r.worst_abs_error==s.ranked[0].worst_abs_error));
        assert_eq!(s.ranked.iter().filter(|r|r.is_minimizer).count(),2);
        assert_eq!(s.ranked.iter().map(|r|r.time_moment).collect::<Vec<_>>(),
            [1.,1.,3.,3.,5.,5.].map(eq));
        let no_bound=six([0.,1.,2.,3.],[1.,-1.,1.,0.],base());
        assert_eq!(no_bound.reason,"unrestricted_offset_not_cancelled");
        assert!(no_bound.ranked.iter().all(|r|!r.is_minimizer));
    }

    #[test]
    fn finite_score_can_exceed_binary64_but_is_not_unbounded() {
        let b=OrderErrorBudget { initial_slope_abs:Some(0.),curvature_abs:0.,
            setting_error_abs:[f64::MAX;4], ..base() };
        let s=six([0.,1.,2.,3.],W,b);
        assert_eq!(s.status,OrderDesignStatus::Ranked);
        assert!(s.ranked.iter().all(|r| r.is_minimizer &&
            r.worst_abs_error==Some([Some(f64::MAX),None])));
        let huge=2.0f64.powi(53);
        let s=six([0.,1.,2.,3.],[huge,1.,-huge,-1.],
            OrderErrorBudget {initial_slope_abs:Some(0.),curvature_abs:0.,..base()});
        assert!(s.ranked.iter().all(|r|r.worst_abs_error==Some(eq(0.))));
    }

    // Independent time-domain oracle: locate sign-change candidates using
    // weighted future-time barycentres. Integrate each unit acceleration
    // on its interval twice, sampling the actual four resulting voltages.
    // Each independent acceleration sign can be chosen to attain its impulse
    // contribution in the same direction. No trapezoid or kernel area used.
    fn extremal_drift(t:&[Rat;4],w:&[Rat;4])->Rat {
        let mut events=t.to_vec();
        for i in 0..3 {
            let sum=(i+1..4).fold(zero(), |a,j|a.add(&w[j]));
            if sum==zero() {continue}
            let root=(i+1..4).fold(zero(), |a,j|a.add(&w[j].mul(&t[j]))).div(&sum);
            if t[i]<root && root<t[i+1] { events.push(root); }
        }
        events.sort();
        let positive_square=|x:Rat| if x.sign()==Ordering::Greater {x.mul(&x)} else {zero()};
        events.windows(2).fold(zero(),|sum,p|{
            let contribution=(0..4).fold(zero(),|a,j|{
                let x=positive_square(t[j].sub(&p[0])).sub(&positive_square(t[j].sub(&p[1])));
                a.add(&w[j].mul(&x).div(&q(2.)))
            });
            sum.add(&abs(&contribution))
        })
    }

    #[test]
    fn signed_impulses_on_original_time_samples_attain_each_reported_bound() {
        let mut count=0;
        for t in [[0.,1.,2.,3.],[-3.,-1.5,0.5,6.],[1.,1.125,2.25,7.5]] {
            for a in -2..=2 { for b in -2..=2 {
                let weights=[a as f64,b as f64,1.,(-1-a-b) as f64];
                let z=six(t,weights,OrderErrorBudget{ initial_slope_abs:Some(0.),..base() });
                for r in z.ranked {
                    let actual=extremal_drift(&t.map(q),&r.order.map(|i|q(weights[i])));
                    assert_eq!(r.exact,Some(actual));
                    count+=1;
                }
            }}
        }
        assert_eq!(count,450);
    }

    #[test]
    fn no_reordering_if_state_route_or_attained_time_is_unqualified() {
        let g=[[0.,1.,2.,3.]];
        for flags in [
            OrderQualifications{order_invariant_branch_or_matched_reset:false,..all()},
            OrderQualifications{sense_plane_and_achieved_settings:false,..all()},
            OrderQualifications{fixed_point_timing_and_valid_error_class:false,..all()},
        ] {
            let z=rank_four_read_orders(V,W,3,&g,base(),flags).unwrap();
            assert_eq!(z.status,OrderDesignStatus::Hold); assert!(z.ranked.is_empty());
        }
        let z=rank_four_read_orders(V,W,3,&vec![g[0];65],base(),all()).unwrap();
        assert_eq!(z.status,OrderDesignStatus::Hold);
        for grids in [vec![], vec![g[0],g[0]], vec![g[0],[0.,1.,2.,4.]],
            vec![[0.,1.,1.,3.]],vec![[0.,1.,2.,f64::NAN]]] {
            assert!(rank_four_read_orders(V,W,3,&grids,base(),all()).is_err());
        }
        for b in [OrderErrorBudget{initial_slope_abs:Some(-1.),..base()},
            OrderErrorBudget{curvature_abs:f64::NAN,..base()},
            OrderErrorBudget{common_gain_abs:-1.,..base()},
            OrderErrorBudget{setting_error_abs:[0.,0.,f64::INFINITY,0.],..base()}] {
            assert!(rank_four_read_orders(V,W,3,&g,b,all()).is_err());
        }
        assert!(rank_four_read_orders(V,[0.;4],3,&g,base(),all()).is_err());
        assert!(rank_four_read_orders(V,W,4,&g,base(),all()).is_err());
        assert!(rank_four_read_orders([f64::NAN;4],W,3,&g,base(),all()).is_err());
    }
}
