//! A fourth *physical square width* at a registered fixed terminal-current grid.
//!
//! On one matched state/branch, assume the four samples at each width obey
//! V_L(I)=a_L+b_L I+c_L I²+K_L I³ and K_L=κ+q/(L+2δ)^6 with κ,q≥0.
//! Geometries can have arbitrary quadratic nuisance terms. This module forecasts
//! K at a fourth width; it cannot forecast its absolute V or identify a device
//! mechanism under arbitrary per-width leads. Only exact achieved knots enter:
//! unequal spacing, interpolation, measurement uncertainty and changing histories
//! are not silently approximated. One stencil does not establish the cubic law.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// Outward binary64 lower/upper endpoints. An absent endpoint means outward
/// overflow on that side only, not missing measurements or infeasibility.
pub type CubicBand = [Option<f64>; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FourthCubicStatus {
    /// Identified offset exactly hit a rational endpoint or bisection midpoint.
    Exact,
    /// Unique admissible offset strictly bracketed; returned intervals are outer.
    Bounded,
    /// All three K are equal: q=0 and κ=K*=K; curvature does not identify δ.
    Flat,
    /// No model obeys the observed three stencils and registered offset band.
    Incompatible,
    /// The unique candidate offset is bracketed, but κ≥0 not certified within
    /// the bisection budget. Enclosures here are conditional, not a witness.
    Hold,
}

#[derive(Clone, Debug)]
pub struct FourthCubicForecast {
    pub status: FourthCubicStatus,
    /// Per-edge offset δ, in the supplied length units; not d=2δ.
    pub offset: Option<CubicBand>,
    /// Geometry-independent current cubic κ.
    pub lead_cubic: Option<CubicBand>,
    /// Coefficient q on the inverse sixth power of effective side.
    pub intrinsic_cubic: Option<CubicBand>,
    /// Predicted K* multiplying I³ at the withheld drawn width.
    pub held_cubic: Option<CubicBand>,
    /// Input K's in the original caller's row order.
    pub train_cubic: [CubicBand; 3],
    pub bisections: usize,
    // For scoring a held band. Never compare to display-rounded endpoints.
    held_exact_outer: Option<[Rat; 2]>,
}

impl FourthCubicForecast {
    /// A postforecast score. Some(true) proves the (existing) model's unique
    /// held scalar is in the closed band; Some(false) proves exclusion. Outer
    /// overlap alone, or unresolved lead sign, yields None. Does not refit.
    pub fn accepts_held_band(&self, held_band: [f64; 2]) -> Result<Option<bool>, String> {
        let [lo, hi] = closed_band(held_band, "held cubic")?;
        if self.status == FourthCubicStatus::Incompatible {
            return Ok(Some(false));
        }
        let r = self.held_exact_outer.as_ref().ok_or("missing held bounds")?;
        if r[1] < lo || r[0] > hi {
            Ok(Some(false))
        } else if self.status != FourthCubicStatus::Hold && r[0] >= lo && r[1] <= hi {
            Ok(Some(true))
        } else {
            Ok(None)
        }
    }
}

fn closed_band(b: [f64; 2], label: &str) -> Result<[Rat; 2], String> {
    if !b.iter().all(|x| x.is_finite()) || b[0] > b[1] {
        return Err(format!("{} band must be finite and ordered", label));
    }
    Ok(b.map(Rat::from_f64))
}

fn outward(lo: &Rat, hi: &Rat) -> CubicBand {
    [lo.bracket()[0], hi.bracket()[1]]
}

fn power3(x: &Rat) -> Rat {
    x.mul(x).mul(x)
}

fn power6(x: &Rat) -> Rat {
    let t = power3(x);
    t.mul(&t)
}

// Φ(d)=D12/D23, D_ij=g_i-g_j, g_i=(L_i+d)^-6. Clear all
// (strictly positive) denominators to compare Φ(d) to the observed Δ12/Δ23.
fn ratio_sign(sides: &[Rat; 4], delta: &Rat, k12: &Rat, k23: &Rat) -> Ordering {
    let d = delta.add(delta);
    let a = power6(&sides[0].add(&d));
    let b = power6(&sides[1].add(&d));
    let c = power6(&sides[2].add(&d));
    b.sub(&a).mul(&c).mul(k23).cmp(&c.sub(&b).mul(&a).mul(k12))
}

// Returns κ, q and K* restricted to the line through the *same* first two
// K observations; only the isolated root also explains the third observation.
fn projection(sides: &[Rat; 4], delta: &Rat, k2: &Rat, k12: &Rat) -> [Rat; 3] {
    let d = delta.add(delta);
    let a = power6(&sides[0].add(&d));
    let b = power6(&sides[1].add(&d));
    let target = power6(&sides[3].add(&d));
    let gap = b.sub(&a);
    let t = k12.mul(&a).div(&gap);
    let kappa = k2.sub(&t);
    let q = t.mul(&b);
    let held = kappa.add(&q.div(&target));
    [kappa, q, held]
}

/// Exact per-width cubic forecast from three voltage stencils and a genuinely
/// distinct withheld square. All inputs are finite binary64 observations
/// interpreted as exact dyadics, not tolerance-matched target current setpoints.
/// The four signed currents must have a common nonzero exact step, ascending or
/// descending. The caller supplies the prospective closed finite δ domain with
/// all four effective widths positive throughout. No held voltage enters.
///
/// For L1<L2<L3, Φ=(g1-g2)/(g2-g3) strictly decreases with d=2δ: its numerator
/// and denominator integrate 6(t+d)^-7 on adjacent ordered intervals. Their
/// log derivatives average -7/(t+d) on the two intervals, strictly smaller on
/// the left. Hence signs at two endpoints certify existence and uniqueness.
///
/// q=Δ12/(g1-g2) increases in δ, and κ=K2-Δ12/(((L2+d)/(L1+d))^6-1)
/// decreases. K*=K2+Δ12(g*-g2)/(g1-g2) also varies monotonically for any
/// fourth width: for L* outside [L1,L2] this is, up to sign and a constant,
/// a ratio of integrals on ordered adjacent intervals; for L* inside it is
/// the right subinterval's share of their sum. Thus endpoint images give safe
/// bounds even in extrapolation. These are brackets of one shared root, never
/// independent nuisance parameters or proof every displayed value is attained.
pub fn forecast_fourth_square_cubic(
    train_sides: [f64; 3],
    held_side: f64,
    current_knots: [f64; 4],
    train_voltage: [[f64; 4]; 3],
    delta_band: [f64; 2],
    max_bisections: usize,
) -> Result<FourthCubicForecast, String> {
    if max_bisections > 128 {
        return Err("max_bisections must be in 0..=128".into());
    }
    if !train_sides.iter().chain(std::iter::once(&held_side)).all(|x| x.is_finite() && *x > 0.0) {
        return Err("all drawn sides must be positive and finite".into());
    }
    let [mut lo, mut hi] = closed_band(delta_band, "offset")?;
    if !current_knots.iter().chain(train_voltage.iter().flatten()).all(|x| x.is_finite()) {
        return Err("all registered current and voltage values must be finite".into());
    }
    let mut ix = [0usize, 1, 2];
    ix.sort_by(|&a, &b| train_sides[a].total_cmp(&train_sides[b]));
    let sizes = [train_sides[ix[0]], train_sides[ix[1]], train_sides[ix[2]], held_side];
    if sizes[0] == sizes[1] || sizes[1] == sizes[2] || sizes[..3].contains(&held_side) {
        return Err("four distinct physical square widths required".into());
    }
    let sides = sizes.map(Rat::from_f64);
    let d = lo.add(&lo);
    if sides.iter().any(|s| s.add(&d).sign() != Ordering::Greater) {
        return Err("all effective widths must be strictly positive over the full offset band".into());
    }
    let knots = current_knots.map(Rat::from_f64);
    let step = knots[1].sub(&knots[0]);
    if step.sign() == Ordering::Equal || knots[2].sub(&knots[1]) != step || knots[3].sub(&knots[2]) != step {
        return Err("four registered signed currents require the same exact nonzero step".into());
    }
    let divisor = power3(&step).mul(&Rat::from_i64(6));
    let three = Rat::from_i64(3);
    let k = train_voltage.map(|row| {
        let v = row.map(Rat::from_f64);
        v[3].sub(&v[0]).sub(&three.mul(&v[2].sub(&v[1]))).div(&divisor)
    });
    let one = |x: &Rat| Some(x.bracket());
    let mut out = FourthCubicForecast {
        status: FourthCubicStatus::Incompatible,
        offset: None, lead_cubic: None, intrinsic_cubic: None, held_cubic: None,
        train_cubic: [k[0].bracket(), k[1].bracket(), k[2].bracket()],
        bisections: 0, held_exact_outer: None,
    };
    let k1 = &k[ix[0]];
    let k2 = &k[ix[1]];
    let k3 = &k[ix[2]];
    if k1 == k2 && k2 == k3 {
        if k1.sign() == Ordering::Less { return Ok(out); }
        out.status = FourthCubicStatus::Flat;
        out.offset = Some(outward(&lo, &hi));
        out.lead_cubic = one(k1);
        out.intrinsic_cubic = one(&Rat::from_i64(0));
        out.held_cubic = one(k1);
        out.held_exact_outer = Some([k1.clone(), k1.clone()]);
        return Ok(out);
    }
    if !(k1 > k2 && k2 > k3 && k3.sign() == Ordering::Greater) {
        return Ok(out);
    }
    let k12 = k1.sub(k2);
    let k23 = k2.sub(k3);
    let eval = |x: &Rat| ratio_sign(&sides, x, &k12, &k23);
    match (eval(&lo), eval(&hi)) {
        (Ordering::Less, _) | (_, Ordering::Greater) => return Ok(out),
        (Ordering::Equal, _) => hi = lo.clone(),
        (_, Ordering::Equal) => lo = hi.clone(),
        _ => {
            for _ in 0..max_bisections {
                let mid = lo.add(&hi).div(&Rat::from_i64(2));
                out.bisections += 1;
                match eval(&mid) {
                    Ordering::Greater => lo = mid,
                    Ordering::Less => hi = mid,
                    Ordering::Equal => { lo = mid.clone(); hi = mid; break; }
                }
            }
        }
    }
    let pl = projection(&sides, &lo, k2, &k12);
    let ph = if hi == lo { pl.clone() } else { projection(&sides, &hi, k2, &k12) };
    // If the root is strictly interior and κ(lo)=0, strict decrease likewise
    // excludes it. Conversely κ(hi)=0 admits a strictly positive interior.
    let exact = lo == hi;
    if pl[0].sign() == Ordering::Less || (!exact && pl[0].sign() == Ordering::Equal) {
        return Ok(out);
    }
    out.status = if ph[0].sign() == Ordering::Less {
        FourthCubicStatus::Hold
    } else if exact {
        FourthCubicStatus::Exact
    } else {
        FourthCubicStatus::Bounded
    };
    out.offset = Some(outward(&lo, &hi));
    let zero = Rat::from_i64(0);
    out.lead_cubic = Some(outward((&ph[0]).max(&zero), &pl[0]));
    out.intrinsic_cubic = Some(outward(&pl[1], &ph[1]));
    let a = (&pl[2]).min(&ph[2]);
    let b = (&pl[2]).max(&ph[2]);
    out.held_cubic = Some(outward(a,b));
    out.held_exact_outer = Some([a.clone(), b.clone()]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const S: [f64; 3] = [1., 3., 7.];
    const T: [f64; 4] = [-2., -1., 0., 1.];
    const G: [f64; 3] = [1. / 64., 1. / 4096., 1. / 262144.];

    fn curves(k: [f64; 3], knots: [f64; 4]) -> [[f64; 4]; 3] {
        std::array::from_fn(|j| knots.map(|x| {
            // All coefficients and fixtures here are dyadic, with small exact products.
            let a = j as f64 + 1.;
            3. * a - a * x + 2. * a * x * x + k[j] * x * x * x
        }))
    }

    fn case(k: [f64; 3], band: [f64; 2], n: usize) -> FourthCubicForecast {
        forecast_fourth_square_cubic(S, 5., T, curves(k, T), band, n).unwrap()
    }

    fn q(n: i64, d: i64) -> Rat {
        Rat::from_i64(n).div(&Rat::from_i64(d))
    }

    #[test]
    fn known_offset_fixture_exactly_identifies_lead_intrinsic_and_held_coefficient() {
        let ks = G.map(|x| x + 1. / 64.);
        let out = case(ks, [0., 1.], 5);
        assert_eq!(out.status, FourthCubicStatus::Exact);
        assert_eq!(out.bisections, 1);
        assert_eq!(out.offset, Some([Some(0.5);2]));
        assert_eq!(out.lead_cubic, Some([Some(1. / 64.);2]));
        assert_eq!(out.intrinsic_cubic, Some([Some(1.);2]));
        assert_eq!(out.train_cubic, ks.map(|x| [Some(x);2]));
        let held = q(365,23328);
        let [l,h] = held.bracket().map(Option::unwrap);
        assert_ne!(l,h);
        assert_eq!(out.held_cubic, Some([Some(l),Some(h)]));
        assert_eq!(out.accepts_held_band([l,h]).unwrap(),Some(true));
        assert_eq!(out.accepts_held_band([l,l]).unwrap(),Some(false));
        assert_eq!(out.accepts_held_band([h,h]).unwrap(),Some(false));
    }

    #[test]
    fn reversing_signed_grid_permuting_widths_and_adding_quadratics_cannot_change_answer() {
        for knots in [[1.5,1.,0.5,0.],[-4.,-2.,0.,2.],[2.,3.,4.,5.]] {
            let ks = G.map(|x| x + 0.125);
            let rows = curves(ks, knots);
            for ix in [[2,0,1],[0,1,2],[1,0,2],[0,2,1],[2,1,0],[1,2,0]] {
                let out = forecast_fourth_square_cubic(ix.map(|i|S[i]),5.,knots,ix.map(|i|rows[i]),[0.5,0.5],0).unwrap();
                assert_eq!(out.status,FourthCubicStatus::Exact);
                assert_eq!(out.bisections,0);
                assert_eq!(out.train_cubic,ix.map(|i|[Some(ks[i]);2]));
                assert_eq!(out.held_cubic,Some(q(1,8).add(&q(1,46656)).bracket()));
            }
        }
    }

    #[test]
    fn flat_curvature_predicts_a_number_even_when_width_offset_is_not_identified() {
        for kval in [0., 0.25] {
            let out = case([kval;3], [-0.375,0.75],0);
            assert_eq!(out.status,FourthCubicStatus::Flat);
            assert_eq!(out.offset,Some([Some(-0.375),Some(0.75)]));
            assert_eq!(out.intrinsic_cubic,Some([Some(0.);2]));
            assert_eq!(out.held_cubic,Some([Some(kval);2]));
            assert_eq!(out.accepts_held_band([kval,kval]).unwrap(),Some(true));
        }
        assert_eq!(case([-0.25;3],[0.,1.],2).status,FourthCubicStatus::Incompatible);
    }

    #[test]
    fn nonmonotone_outofprior_and_negative_lead_are_incompatible_not_poor_fits() {
        let mut k = G.map(|x| x + 1. / 64.);
        for kk in [[k[0],k[0],k[2]],[k[1],k[0],k[2]],[k[0],k[1],0.],[k[2],k[1],k[0]]] {
            assert_eq!(case(kk,[0.,1.],1).status,FourthCubicStatus::Incompatible);
        }
        for band in [[0.75,1.],[-0.25,0.25]] {
            assert_eq!(case(k,band,0).status,FourthCubicStatus::Incompatible);
        }
        for x in &mut k { *x -= 1./64. + 1./1048576.; } // retains positive K3 but κ<0
        let out = case(k,[0.5,0.5],0);
        assert_eq!(out.status,FourthCubicStatus::Incompatible);
        assert_eq!(out.held_cubic,None);
        assert_eq!(out.accepts_held_band([-1.,1.]).unwrap(),Some(false));
    }

    #[test]
    fn finite_budget_preserves_root_and_refuses_unproven_lead_sign_or_outer_overlap() {
        // κ=0 on the true root. Root 1/2 is never a midpoint of [0,3/2].
        let hold = case(G,[0.,1.5],4);
        assert_eq!(hold.status,FourthCubicStatus::Hold);
        assert_eq!(hold.accepts_held_band([-1.,1.]).unwrap(),None);
        assert_eq!(hold.accepts_held_band([2.,3.]).unwrap(),Some(false));
        assert_eq!(case(G,[0.,0.5],0).status,FourthCubicStatus::Exact);
        assert_eq!(case(G,[0.5,1.],0).status,FourthCubicStatus::Exact);
        // Change the exact train ratio from 64 to 63 while keeping κ safely positive.
        let k = [2., 1. + 1./64., 1.];
        let coarse = case(k,[0.,1.],0);
        assert_eq!(coarse.status,FourthCubicStatus::Bounded);
        assert_eq!(coarse.accepts_held_band([0.,4.]).unwrap(),Some(true));
        assert_eq!(coarse.accepts_held_band([3.,4.]).unwrap(),Some(false));
        let display = coarse.held_cubic.unwrap().map(Option::unwrap);
        let m = (display[0]+display[1])*0.5;
        assert_eq!(coarse.accepts_held_band([m,m]).unwrap(),None);
        let fine = case(k,[0.,1.],16);
        assert_eq!(fine.status,FourthCubicStatus::Bounded);
        assert!(fine.offset.unwrap()[1].unwrap()-fine.offset.unwrap()[0].unwrap() <= 1./65536.);
        assert!(fine.held_cubic.unwrap()[0].unwrap() >= display[0]);
        assert!(fine.held_cubic.unwrap()[1].unwrap() <= display[1]);
    }

    #[test]
    fn rigorous_outer_bounds_across_held_width_positions_and_offset_signs() {
        for delta in [-0.25,0.,0.125,0.25,0.5] {
            let sides = [2.,4.,8.].map(|u|u-2.*delta);
            let ks = G.map(|x| x*2.+0.125);
            for u in [1.5,3.,5.,9.] {
                let expected = q(1,8).add(&Rat::from_i64(2).div(&power6(&Rat::from_f64(u))));
                let prior = [delta-0.125,delta+0.25]; // true δ is 1/3 across, never dyadically hit
                let mut previous: Option<[Rat;2]> = None;
                for bits in [0,2,5] {
                    let r = forecast_fourth_square_cubic(sides,u-2.*delta,T,curves(ks,T),prior,bits).unwrap();
                    assert_eq!(r.status,FourthCubicStatus::Bounded);
                    let bounds = r.held_exact_outer.unwrap();
                    assert!(bounds[0] < expected && expected < bounds[1]);
                    if let Some(old) = previous { assert!(bounds[0] >= old[0] && bounds[1] <= old[1]); }
                    previous = Some(bounds);
                }
            }
        }
    }

    #[test]
    fn malformed_registration_rejects_noisy_near_knots_and_partial_positive_domains() {
        let v = curves(G,T);
        let call = |s,held,t,v,d,n|forecast_fourth_square_cubic(s,held,t,v,d,n);
        for t in [[0.,0.,0.,0.],[0.,1.,2.,f64::from_bits(3.0f64.to_bits()+1)],[f64::NAN,0.,1.,2.]] {
            assert!(call(S,5.,t,v,[0.,1.],1).is_err());
        }
        for (s,held,d) in [(S,3.,[0.,1.]),([1.,1.,7.],5.,[0.,1.]),(S,5.,[-0.5,0.]),(S,0.25,[-0.125,0.]),(S,5.,[1.,0.]),(S,f64::INFINITY,[0.,1.])] {
            assert!(call(s,held,T,v,d,1).is_err());
        }
        let mut bad = v;
        bad[2][3] = f64::NAN;
        assert!(call(S,5.,T,bad,[0.,1.],1).is_err());
        assert!(call(S,5.,T,v,[0.,1.],129).is_err());
        let out = case([0.;3],[0.,1.],1);
        assert!(out.accepts_held_band([1.,0.]).is_err());
        assert!(out.accepts_held_band([0.,f64::INFINITY]).is_err());
    }
}
