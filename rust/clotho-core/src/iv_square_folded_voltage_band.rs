//! Static current projection of a preissued **terminal-voltage band**.
//!
//! The true terminal voltage may be anywhere in one closed hard band. For
//! each admitted segment of an independently qualified, piecewise-affine
//! local law, project all pairs satisfying `V = x + r I + k I³`. The result
//! is an existential union: different currents can require different voltages.
//! It is not the union of just the two endpoint-voltage predictions, does not
//! fill gaps between branches, and does not select a dynamic equilibrium.
//!
//! A later, narrower same-event voltage observation can be scored *jointly*
//! with the current band. Testing both marginals separately gives false hits.
//! Marginal instrument intervals alone do not certify the joint Cartesian
//! observation, the local law between sampled knots, or the qualified plane.

use crate::iv_cubic_closed_support::{solve_closed, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_folded_terminal::{
    FoldedKind, FoldedRelation, FoldedStatus, FoldedTerminalModel,
};

type Band = [Rat; 2];
fn z() -> Rat { Rat::from_i64(0) }
fn valid(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0] <= b[1] }
fn contains(outer: [f64; 2], inner: [f64; 2]) -> bool {
    outer[0] <= inner[0] && inner[1] <= outer[1]
}
fn display(b: [Option<f64>; 2]) -> Result<[f64; 2], String> {
    match b {
        [Some(a), Some(c)] => Ok([a, c]),
        _ => Err("folded-band current outside its finite segment endpoints".into()),
    }
}

/// Exact point or interval. Each endpoint is displayed as two directed
/// binary64 neighbors; use the scoring methods instead of treating a
/// numeric display bracket as the true support.
#[derive(Clone, Debug, PartialEq)]
pub struct VoltageBandComponent {
    pub kind: FoldedKind,
    pub lower_a: [f64; 2],
    pub upper_a: [f64; 2],
}

// For nonconstant current, retain a positive denominator and the numerator
// of the exact V(I) polynomial. Keep the full reachable V interval at a flat
// current segment: choosing one representative x would throw away solutions.
#[derive(Clone, Debug)]
enum Cell {
    FlatCurrent { i: Rat, voltage: Band },
    Graphed { current: Band, denominator: Rat, p: [Rat; 4] },
}

impl Cell {
    fn make(a: [f64; 2], b: [f64; 2], r: &Rat, k: &Rat) -> Self {
        let [xa, ia] = a.map(Rat::from_f64);
        let [xb, ib] = b.map(Rat::from_f64);
        if ia == ib {
            let drop = ia.mul(&r.add(&k.mul(&ia).mul(&ia)));
            return Self::FlatCurrent { i: ia, voltage: [xa.add(&drop), xb.add(&drop)] };
        }
        // Orient by increasing I, not increasing x. Then dI>0, so neither
        // inequality sign changes on a negative-slope local branch.
        let (x0, i0, x1, i1) = if ia < ib { (xa, ia, xb, ib) } else { (xb, ib, xa, ia) };
        let dx = x1.sub(&x0);
        let di = i1.sub(&i0);
        let p = [di.mul(&x0).sub(&dx.mul(&i0)), dx.add(&di.mul(r)), z(), di.mul(k)];
        Self::Graphed { current: [i0, i1], denominator: di, p }
    }

    fn support(&self, v: &Band, a: &Band) -> Result<Support, &'static str> {
        match self {
            Self::FlatCurrent { i, voltage } => {
                if i < &a[0] || i > &a[1] || voltage[0] > v[1] || v[0] > voltage[1] {
                    return Ok(Support::empty());
                }
                solve_closed(&[], &[i.clone(), i.clone()])
            }
            Self::Graphed { current, denominator, p } => {
                let lo = current[0].clone().max(a[0].clone());
                let hi = current[1].clone().min(a[1].clone());
                if lo > hi { return Ok(Support::empty()); }
                // Both inequalities contain the same I, hence the same local x.
                let mut lower = p.clone();
                lower[0] = lower[0].sub(&denominator.mul(&v[0]));
                let mut upper = std::array::from_fn(|j| z().sub(&p[j]));
                upper[0] = upper[0].add(&denominator.mul(&v[1]));
                solve_closed(&[lower, upper], &[lo, hi])
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct FoldedVoltageBandPrediction {
    pub status: FoldedStatus,
    pub reason: &'static str,
    pub components: Vec<VoltageBandComponent>,
    terminal_v: [f64; 2],
    aperture_a: [f64; 2],
    exact: Support,
    cells: Vec<Cell>,
}

impl FoldedVoltageBandPrediction {
    fn hold(reason: &'static str, terminal_v: [f64; 2], aperture_a: [f64; 2]) -> Self {
        Self { status: FoldedStatus::Hold, reason, components: Vec::new(),
            terminal_v, aperture_a, exact: Support::empty(), cells: Vec::new() }
    }

    /// Can any current in this band occur for *some* terminal voltage in
    /// the issued band? A measured current outside the calibrated aperture
    /// is unqualified rather than evidence against the model.
    pub fn score_current(&self, observed_a: [f64; 2]) -> Result<FoldedRelation, String> {
        if !valid(observed_a) { return Err("finite ordered measured current band required".into()); }
        if self.status == FoldedStatus::Hold || !contains(self.aperture_a, observed_a) {
            return Ok(FoldedRelation::NoPrediction);
        }
        let hit = self.exact.intersects(&observed_a.map(Rat::from_f64))?;
        Ok(if hit { FoldedRelation::IntersectsStaticSupport } else { FoldedRelation::Disjoint })
    }

    /// Score a delayed *joint* Cartesian voltage/current hard observation at
    /// the same independently qualified state, event and sense plane. The
    /// true achieved voltage must be certified within the preissued band;
    /// do not silently intersect a wider or out-of-envelope measurement.
    pub fn score_pair(&self, achieved_terminal_v: [f64; 2], observed_a: [f64; 2],
                      same_event_qualified: bool) -> Result<FoldedRelation, String> {
        if !valid(achieved_terminal_v) || !valid(observed_a) {
            return Err("finite ordered achieved terminal and current bands required".into());
        }
        if !same_event_qualified || self.status == FoldedStatus::Hold
            || !contains(self.terminal_v, achieved_terminal_v) || !contains(self.aperture_a, observed_a) {
            return Ok(FoldedRelation::NoPrediction);
        }
        let marginal = self.score_current(observed_a)?;
        if marginal != FoldedRelation::IntersectsStaticSupport || achieved_terminal_v == self.terminal_v {
            return Ok(marginal);
        }
        let v = achieved_terminal_v.map(Rat::from_f64);
        let a = observed_a.map(Rat::from_f64);
        let mut unresolved = false;
        for c in &self.cells {
            match c.support(&v, &a) {
                Ok(s) if !s.components().is_empty() => return Ok(FoldedRelation::IntersectsStaticSupport),
                Ok(_) => {},
                Err(_) => unresolved = true,
            }
        }
        Ok(if unresolved { FoldedRelation::NoPrediction } else { FoldedRelation::Disjoint })
    }
}

/// Predict before observing any held current. The model's qualification must
/// cover the complete hard voltage band, not just its midpoint. Every current
/// on every admitted cell must lie inside the independently qualified current
/// aperture for this lead model; a partial calibration never clips away a
/// potentially valid branch. A denied cell is never interpolated. Its shared
/// endpoint can still be supported by an adjacent admitted closed cell.
pub fn predict_folded_voltage_band(model: &FoldedTerminalModel, terminal_v: [f64; 2],
                                   qualified_current_a: [f64; 2])
    -> Result<FoldedVoltageBandPrediction, String> {
    let knots = &model.knots_vi;
    if !valid(terminal_v) || !valid(qualified_current_a)
        || !model.r_ohm.is_finite() || model.r_ohm < 0.
        || !model.k_v_per_a3.is_finite() || model.k_v_per_a3 < 0.
        || knots.len() < 2 || model.segment_allowed.len() != knots.len() - 1
        || !knots.iter().flatten().all(|x| x.is_finite())
        || !knots.windows(2).all(|p| p[0][0] < p[1][0]) {
        return Err("expected finite ordered terminal and current bands, strictly increasing local knots, one flag per segment and a nonnegative fixed lead".into());
    }
    let hold = |reason| FoldedVoltageBandPrediction::hold(reason, terminal_v, qualified_current_a);
    if !model.qualified { return Ok(hold("static_local_law_or_common_lead_unqualified")); }
    if !model.local_domain_attested { return Ok(hold("local_domain_not_attested_for_whole_terminal_band")); }
    let active = model.segment_allowed.iter().filter(|&&ok| ok).count();
    if active == 0 { return Ok(hold("no_qualified_local_segment")); }
    if active > 256 { return Ok(hold("active_segment_budget_exceeded")); }
    let (r, k) = (Rat::from_f64(model.r_ohm), Rat::from_f64(model.k_v_per_a3));
    let v = terminal_v.map(Rat::from_f64);
    let aperture = qualified_current_a.map(Rat::from_f64);
    let mut cells = Vec::with_capacity(active);
    let mut parts = Vec::with_capacity(active);
    for (j, p) in knots.windows(2).enumerate() {
        if !model.segment_allowed[j] { continue; }
        if p.iter().any(|pt| pt[1] < qualified_current_a[0] || pt[1] > qualified_current_a[1]) {
            return Ok(hold("permitted_local_current_excursion_outside_qualified_aperture"));
        }
        let cell = Cell::make(p[0], p[1], &r, &k);
        match cell.support(&v, &aperture) {
            Ok(s) => parts.push(s),
            Err(reason) => return Ok(hold(reason)),
        }
        cells.push(cell);
    }
    let exact = Support::union_all(parts);
    let components: Vec<VoltageBandComponent> = exact.components().iter().map(|c| {
        Ok::<_, String>(VoltageBandComponent {
            kind: if c.is_point() { FoldedKind::Point } else { FoldedKind::Interval },
            lower_a: display(c.lower.bracket())?, upper_a: display(c.upper.bracket())?,
        })
    }).collect::<Result<_, _>>()?;
    let (status, reason) = if components.is_empty() {
        (FoldedStatus::NoStaticSolution, "no_attested_static_solution_in_closed_terminal_band")
    } else {
        (FoldedStatus::StaticSupport, "static_terminal_band_current_projection")
    };
    Ok(FoldedVoltageBandPrediction {
        status, reason, components, terminal_v, aperture_a: qualified_current_a, exact, cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_folded_terminal::predict_folded_terminal_current;
    use FoldedKind::{Interval, Point};
    use FoldedRelation::{Disjoint, IntersectsStaticSupport as Hit, NoPrediction};
    use FoldedStatus::{Hold, NoStaticSolution, StaticSupport};

    fn model(q: &[[f64;2]], r: f64, k: f64) -> FoldedTerminalModel {
        FoldedTerminalModel { knots_vi:q.to_vec(), segment_allowed:vec![true;q.len()-1],
            r_ohm:r, k_v_per_a3:k, qualified:true, local_domain_attested:true }
    }
    fn issue(m: &FoldedTerminalModel, v: [f64;2]) -> FoldedVoltageBandPrediction {
        predict_folded_voltage_band(m,v,[-32.,32.]).unwrap()
    }

    #[test]
    fn noisy_fold_has_two_intervals_not_their_hull_or_just_boundary_voltages() {
        let m = model(&[[1.,2.],[3.,0.]],0.125,0.5);
        let set = 21./8.;
        let delta = 1./128.;
        let p = issue(&m,[set-delta,set+delta]);
        assert_eq!(p.status,StaticSupport);
        assert_eq!(p.components.len(),2);
        assert!(p.components.iter().all(|s| s.kind==Interval));
        assert!(p.components[0].lower_a[0] > 0.48 && p.components[0].lower_a[1] < 0.49);
        assert!(p.components[0].upper_a[0] > 0.51 && p.components[0].upper_a[1] < 0.52);
        assert!(p.components[1].lower_a[0] > 0.98 && p.components[1].lower_a[1] < 0.99);
        assert!(p.components[1].upper_a[0] > 1.01 && p.components[1].upper_a[1] < 1.02);
        assert_eq!(p.score_current([11./16.,13./16.]).unwrap(),Disjoint);
        // I=0.5 and I=1 both correspond to the INTERIOR true V, not one of
        // the two endpoint voltages. Solving just those endpoints would fail.
        for i in [0.5,1.] {
            assert_eq!(p.score_current([i,i]).unwrap(),Hit);
            assert_eq!(p.score_pair([set,set],[i,i],true).unwrap(),Hit);
            assert_eq!(p.score_pair([set-delta,set-delta],[i,i],true).unwrap(),Disjoint);
            assert_eq!(p.score_pair([set+delta,set+delta],[i,i],true).unwrap(),Disjoint);
        }
        // The larger band really fills the old gap, by reaching the
        // interior turning voltage, not by unconditionally taking a hull.
        let wide = issue(&m,[2.5,set+delta]);
        assert_eq!(wide.components.len(),1);
        assert_eq!(wide.score_current([0.75,0.75]).unwrap(),Hit);
    }

    #[test]
    fn closed_tangent_missing_tangent_and_two_intervals_in_one_binary64_bin() {
        // V=2−9I+27I³ has a stationary minimum of exactly 0 at I=1/3.
        // Both nonzero-width components for [t,2t] lie inside the SAME
        // binary64 bin. They must not merge on their displayed neighbors.
        let m = model(&[[-2.5,0.5],[2.,0.]],0.,27.);
        let t = f64::from_bits((1023-125)<<52);
        let a:f64 = 1./3.;
        let b = f64::from_bits(a.to_bits()+1);
        let p = issue(&m,[-t,0.]);
        assert_eq!(p.components.len(),1);
        assert_eq!(p.components[0].kind,Point);
        assert_eq!(p.components[0].lower_a,[a,b]);
        assert_eq!(p.score_current([a,a]).unwrap(),Disjoint);
        assert_eq!(p.score_current([b,b]).unwrap(),Disjoint);
        assert_eq!(p.score_current([a,b]).unwrap(),Hit);
        assert_eq!(issue(&m,[-2.*t,-t]).status,NoStaticSolution);
        let two = issue(&m,[t,2.*t]);
        assert_eq!(two.components.len(),2);
        for c in &two.components {
            assert_eq!(c.kind,Interval);
            assert_eq!(c.lower_a,[a,b]);
            assert_eq!(c.upper_a,[a,b]);
        }
        let joined = issue(&m,[0.,2.*t]);
        assert_eq!(joined.components.len(),1);
        assert_eq!(joined.components[0].kind,Interval);
        // The single exact simultaneous hit at the interior of [a,b] is
        // invisible to tests of just the measured current band endpoints.
        assert_eq!(joined.score_pair([0.,0.],[a,b],true).unwrap(),Hit);
        assert_eq!(joined.score_pair([0.,0.],[b,b],true).unwrap(),Disjoint);
    }

    #[test]
    fn horizontal_current_and_constant_terminal_keep_their_full_closed_images() {
        let m = model(&[[0.,2.],[2.,2.]],0.5,0.);
        let p = issue(&m,[2.,4.]);
        assert_eq!(p.components.len(),1);
        assert_eq!(p.components[0].kind,Point);
        assert_eq!(p.components[0].lower_a,[2.;2]);
        assert_eq!(p.score_pair([3.,4.],[2.,2.],true).unwrap(),Hit);
        assert_eq!(p.score_pair([3.5,4.],[2.,2.],true).unwrap(),Disjoint);
        let flat = model(&[[0.,4.],[1.,3.],[2.,2.]],1.,0.);
        let q=issue(&flat,[4.,5.]);
        assert_eq!(q.components.len(),1);
        assert_eq!(q.components[0], VoltageBandComponent {
            kind:Interval,lower_a:[2.;2],upper_a:[4.;2]
        });
        assert_eq!(q.score_pair([4.,4.],[2.25,2.75],true).unwrap(),Hit);
        assert_eq!(q.score_pair([4.25,5.],[2.25,2.75],true).unwrap(),Disjoint);
        assert_eq!(issue(&flat,[3.,3.5]).status,NoStaticSolution);
    }

    #[test]
    fn gap_closed_endpoints_and_joint_event_identity() {
        let mut m = model(&[[0.25,5.25],[1.,6.],[2.,1.],[4.,3.]],1.,0.);
        let b = [6.-1./32.,6.+1./32.];
        assert_eq!(issue(&m,b).components.len(),3);
        m.segment_allowed[1]=false;
        let p = issue(&m,b);
        assert_eq!(p.components.len(),2);
        assert_eq!(p.score_current([4.75,4.75]).unwrap(),Disjoint);
        assert_eq!(p.score_current([5.5,5.5]).unwrap(),Hit);
        assert_eq!(p.score_pair([6.,6.],[5.5,5.5],false).unwrap(),NoPrediction);
        // Shared local boundary x=1 still belongs to the first closed cell.
        let at = issue(&m,[7.,7.]);
        assert_eq!(at.score_current([6.,6.]).unwrap(),Hit);
        let rise = model(&[[0.,0.],[2.,2.]],0.,0.);
        let s = issue(&rise,[0.,2.]);
        assert_eq!(s.score_current([0.25,0.5]).unwrap(),Hit);
        assert_eq!(s.score_pair([1.5,1.75],[0.25,0.5],true).unwrap(),Disjoint);
        assert_eq!(s.score_pair([0.5,1.],[0.25,0.5],true).unwrap(),Hit);
        assert_eq!(s.score_pair([1.75,2.25],[2.,2.],true).unwrap(),NoPrediction);
    }

    #[test]
    fn zero_width_frozen_voltage_reproduces_exact_static_solver_for_signed_laws() {
        let fixtures = [
            model(&[[-1.,2.],[0.,-2.],[1.,0.],[3.,1.]],1.,0.5),
            model(&[[0.25,5.25],[1.,6.],[2.,1.],[4.,3.]],1.,0.),
            model(&[[0.,4.],[1.,3.],[2.,2.]],1.,0.),
        ];
        for m in &fixtures {
            for j in -8..=32 {
                let v=f64::from(j)/4.;
                let old=predict_folded_terminal_current(m,v).unwrap();
                let new=issue(m,[v,v]);
                assert_eq!(new.status,old.status);
                assert_eq!(new.components.len(),old.components.len());
                for (a,b) in new.components.iter().zip(&old.components) {
                    assert_eq!((a.kind,a.lower_a,a.upper_a),(b.kind,b.lower_a,b.upper_a));
                }
            }
        }
    }

    #[test]
    fn admitted_signed_currents_match_direct_local_window_intersection() {
        // Direct substitution in x: for a fixed trial I, the possible x form
        // [Vlo−H(I),Vhi−H(I)]. Intersect with each original cell; compare I
        // to the affine values at the two remaining ends without division.
        // All data and operations here are small exactly representable dyadics.
        let knots=[[-2.,1.],[-1.,-1.5],[0.,-1.5],[0.5,1.],[2.,-2.]];
        let mut trials=0;
        for (r,k) in [(0.,0.),(1.,0.),(0.25,0.5)] {
            for flags in [[true,true,true,true],[true,false,true,false]] {
                let mut m=model(&knots,r,k); m.segment_allowed=flags.to_vec();
                for j in -3..=3 {
                    let center=f64::from(j)/2.;
                    let outer=[center-0.75,center+0.75];
                    let p=issue(&m,outer);
                    for h in [[center-0.75,center-0.5],[center-0.125,center+0.125],outer] {
                        for n in -20..=12 {
                            let i=f64::from(n)/8.;
                            let drop=r*i+k*i*i*i;
                            let check=|v:[f64;2]| knots.windows(2).enumerate().any(|(index,w)| {
                                let [x0,i0]=w[0]; let [x1,i1]=w[1];
                                let a=(v[0]-drop).max(x0); let b=(v[1]-drop).min(x1);
                                let lhs=(i-i0)*(x1-x0);
                                let y0=(i1-i0)*(a-x0); let y1=(i1-i0)*(b-x0);
                                flags[index] && a<=b && y0.min(y1)<=lhs && lhs<=y0.max(y1)
                            });
                            assert_eq!(p.score_current([i,i]).unwrap()==Hit,check(outer));
                            assert_eq!(p.score_pair(h,[i,i],true).unwrap()==Hit,check(h));
                            trials+=1;
                        }
                    }
                }
            }
        }
        assert_eq!(trials,4158);
    }

    #[test]
    fn validation_and_qualification_precede_any_exclusion() {
        let mut m = model(&[[0.,0.],[1.,1.],[2.,2.]],0.25,0.);
        m.segment_allowed[1]=false;
        let s=predict_folded_voltage_band(&m,[0.,2.],[0.,1.]).unwrap();
        assert_eq!(s.status,StaticSupport);
        assert_eq!(s.score_current([0.5,1.1]).unwrap(),NoPrediction);
        // The same unsupported excursion cannot be dropped from an allowed cell.
        m.segment_allowed[1]=true;
        assert_eq!(predict_folded_voltage_band(&m,[0.,2.],[0.,1.]).unwrap().status,Hold);
        m.local_domain_attested=false;
        assert_eq!(issue(&m,[0.,0.]).score_current([0.,0.]).unwrap(),NoPrediction);
        m.local_domain_attested=true; m.qualified=false;
        assert_eq!(issue(&m,[0.,5.]).status,Hold);
        assert!(predict_folded_voltage_band(&m,[2.,1.],[0.,1.]).is_err());
        assert!(predict_folded_voltage_band(&m,[1.,2.],[0.,f64::INFINITY]).is_err());
        m.k_v_per_a3=-0.1;
        assert!(predict_folded_voltage_band(&m,[1.,2.],[0.,1.]).is_err());
        assert!(s.score_pair([f64::NAN,0.],[2.,2.],false).is_err());
        assert!(s.score_current([1.,0.]).is_err());
        let long:Vec<[f64;2]>=(0..258).map(|j|[f64::from(j),1.]).collect();
        assert_eq!(issue(&model(&long,0.,0.),[1.,1.]).status,Hold);
    }
}
