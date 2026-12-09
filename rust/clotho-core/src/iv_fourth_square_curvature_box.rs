//! Sharp voltage support at a held square size, at one independently registered
//! actual current density, bias branch and state. The conditional law is
//! V(L) = a + b L + q L² on all four geometries; the coefficients are free
//! across different densities. Here q is the *coefficient* (half the second
//! derivative), in volts per unit side squared. A local derivative bound alone
//! does not imply a single global quadratic. An external calibration of q is
//! extra information, not a win against a model given fewer observations.
//!
//! Voltage inputs are simultaneous closed hard bounds on distinct source
//! ordinates (Cartesian product, no additional error correlation imposed).
//! No held voltage enters issuance. With two anchors a finite q budget bounds
//! the missing degree of freedom. With three anchors the same vector of actual
//! source voltages must satisfy both the curvature slab and the held prediction;
//! independently intersecting marginal projections would lose that dependence.
//! These are conditional identification intervals, not coverage probabilities.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// Each *exact* endpoint is enclosed by its two adjacent binary64 values.
/// None on the outer side denotes binary64 overflow, not unbounded support.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureBoxBand {
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CurvatureBoxStatus {
    Projected,
    MissingSupport,
    UnqualifiedDensity,
    UnqualifiedCurvature,
    IncompatibleCurvature,
}

#[derive(Clone, Debug)]
struct Band {
    lo: Rat,
    hi: Rat,
}

impl Band {
    fn parse(raw: [f64; 2]) -> Result<Self, String> {
        if !raw[0].is_finite() || !raw[1].is_finite() || raw[0] > raw[1] {
            return Err("bounds must be finite, ordered, closed intervals".into());
        }
        Ok(Self { lo: Rat::from_f64(raw[0]), hi: Rat::from_f64(raw[1]) })
    }

    fn display(&self) -> CurvatureBoxBand {
        CurvatureBoxBand { lower: self.lo.bracket(), upper: self.hi.bracket() }
    }

    fn intersection(&self, b: &Self) -> Option<Self> {
        let lo = self.lo.clone().max(b.lo.clone());
        let hi = self.hi.clone().min(b.hi.clone());
        (lo <= hi).then_some(Self { lo, hi })
    }

    fn endpoint(&self, high: usize) -> &Rat {
        if high == 0 { &self.lo } else { &self.hi }
    }

    fn contains(&self, q: &Rat) -> bool { self.lo <= *q && *q <= self.hi }
}

#[derive(Clone, Debug)]
pub struct CurvatureBoxForecast {
    pub status: CurvatureBoxStatus,
    pub voltage_v: Option<CurvatureBoxBand>,
    /// Exact same-input quadratic Lagrange projection with *no external q bound*.
    /// None if density registration is unqualified or fewer than three anchors.
    pub no_prior_voltage_v: Option<CurvatureBoxBand>,
    /// q attainable from three qualified source voltage bands before calibration.
    pub source_implied_quadratic: Option<CurvatureBoxBand>,
    /// q after intersection, or the external q when only two anchors were read.
    pub feasible_quadratic: Option<CurvatureBoxBand>,
    exact_v: Option<Band>,
}

impl CurvatureBoxForecast {
    fn new(status: CurvatureBoxStatus) -> Self {
        Self {
            status, voltage_v: None, no_prior_voltage_v: None, source_implied_quadratic: None,
            feasible_quadratic: None, exact_v: None,
        }
    }

    fn project(&mut self, voltage: Band, q: &Band) {
        self.status = CurvatureBoxStatus::Projected;
        self.voltage_v = Some(voltage.display());
        self.feasible_quadratic = Some(q.display());
        self.exact_v = Some(voltage);
    }

    /// Compatibility of an independently observed held interval with the *issued*
    /// exact projection; outward-rounded neighbors alone do not match. None
    /// means no forecast was issued, not an observed disagreement.
    pub fn score_held_band(&self, held: [f64; 2]) -> Result<Option<bool>, String> {
        let b = Band::parse(held)?;
        Ok(self.exact_v.as_ref().map(|v| v.intersection(&b).is_some()))
    }
}

fn box_projection(w: &[Rat; 3], y: [&Band; 3]) -> Band {
    let mut lo = Rat::from_i64(0);
    let mut hi = lo.clone();
    for i in 0..3 {
        let neg = usize::from(w[i].sign() == Ordering::Less);
        lo = lo.add(&w[i].mul(y[i].endpoint(neg)));
        hi = hi.add(&w[i].mul(y[i].endpoint(1 - neg)));
    }
    Band { lo, hi }
}

fn dot(w: &[Rat; 3], y: [&Rat; 3]) -> Rat {
    w[0].mul(y[0]).add(&w[1].mul(y[1])).add(&w[2].mul(y[2]))
}

fn take(extrema: &mut Option<Band>, v: Rat) {
    if let Some(b) = extrema {
        if v < b.lo { b.lo = v; } else if v > b.hi { b.hi = v; }
    } else {
        *extrema = Some(Band { lo: v.clone(), hi: v });
    }
}

/// In source-ordinate coordinates the vertices after clipping a box between
/// two parallel planes are retained corners and intersections of an original
/// edge with either delimiting plane. Degenerate boxes/slabs are included:
/// a point or face at equality belongs to this closed set. Compactness and
/// convexity make the two attained extrema a sharp interval.
fn clipped_projection(v: &[Rat; 3], c: &[Rat; 3], y: [&Band; 3], slab: &Band) -> Option<Band> {
    let mut extrema = None;
    for mask in 0..8 {
        let corner = std::array::from_fn(|i| y[i].endpoint((mask >> i) & 1));
        if slab.contains(&dot(c, corner)) { take(&mut extrema, dot(v, corner)); }
    }
    for free in 0..3 {
        let i = (free + 1) % 3;
        let j = (free + 2) % 3;
        for mask in 0..4 {
            let a = y[i].endpoint(mask & 1);
            let b = y[j].endpoint((mask >> 1) & 1);
            let base_q = c[i].mul(a).add(&c[j].mul(b));
            let base_v = v[i].mul(a).add(&v[j].mul(b));
            for end in [&slab.lo, &slab.hi] {
                // c[free] = 1 / ((Lfree-Li)*(Lfree-Lj)) is never zero.
                let t = end.sub(&base_q).div(&c[free]);
                if y[free].contains(&t) { take(&mut extrema, base_v.add(&v[free].mul(&t))); }
            }
        }
    }
    extrema
}

/// All sides are positive finite nominal lengths in one unit, not necessarily
/// sorted, and the target size is withheld. actual_density is the finite signed
/// query coordinate; registration and same-state/branch are supplied externally,
/// never inferred by dividing the command current by nominal area. There is no
/// transfer across densities here. If supplied, quadratic_coefficient must bound
/// q independently of the held labels at this same query. A supplied but
/// unqualified prior is not quietly used or substituted. No physical sign on q,
/// nor a particular origin of the curvature, is assumed.
pub fn forecast_fourth_square_curvature_box(
    train_sides: [f64; 3],
    held_side: f64,
    actual_density: f64,
    source_voltage_v: [Option<[f64; 2]>; 3],
    quadratic_coefficient: Option<[f64; 2]>,
    matched_density_branch_qualified: bool,
    independent_curvature_qualified: bool,
) -> Result<CurvatureBoxForecast, String> {
    let all = [train_sides[0], train_sides[1], train_sides[2], held_side];
    for (i, &side) in all.iter().enumerate() {
        if !side.is_finite() || side <= 0. || all[..i].contains(&side) {
            return Err("the four square sides must be finite, distinct, and positive".into());
        }
    }
    if !actual_density.is_finite() { return Err("actual density must be finite".into()); }
    let source: Vec<_> = source_voltage_v.into_iter().enumerate()
        .filter_map(|(i, b)| b.map(|x| Band::parse(x).map(|v| (i, v))))
        .collect::<Result<_, _>>()?;
    let prior = quadratic_coefficient.map(Band::parse).transpose()?;
    if !matched_density_branch_qualified {
        return Ok(CurvatureBoxForecast::new(CurvatureBoxStatus::UnqualifiedDensity));
    }
    let unqualified_q = prior.is_some() && !independent_curvature_qualified;
    let initial = if unqualified_q { CurvatureBoxStatus::UnqualifiedCurvature }
                  else { CurvatureBoxStatus::MissingSupport };
    let mut out = CurvatureBoxForecast::new(initial);
    let l = train_sides.map(Rat::from_f64);
    let h = Rat::from_f64(held_side);
    let one = Rat::from_i64(1);
    if source.len() == 2 && !unqualified_q {
        if let Some(q) = prior {
            let (i, ui) = &source[0];
            let (j, uj) = &source[1];
            // Linear interpolant through two anchors plus q(L*-Li)(L*-Lj).
            let w = [h.sub(&l[*j]).div(&l[*i].sub(&l[*j])),
                     h.sub(&l[*i]).div(&l[*j].sub(&l[*i])),
                     h.sub(&l[*i]).mul(&h.sub(&l[*j]))];
            out.project(box_projection(&w, [ui, uj, &q]), &q);
        }
        return Ok(out);
    }
    if source.len() != 3 { return Ok(out); }

    let y = [&source[0].1, &source[1].1, &source[2].1];
    let coeff: [Rat; 3] = std::array::from_fn(|i| {
        let j = (i+1) % 3;
        let k = (i+2) % 3;
        one.div(&l[i].sub(&l[j]).mul(&l[i].sub(&l[k])))
    });
    let target_w = std::array::from_fn(|i| {
        coeff[i].mul(&h.sub(&l[(i+1)%3])).mul(&h.sub(&l[(i+2)%3]))
    });
    let q_source = box_projection(&coeff, y);
    let v_source = box_projection(&target_w, y);
    out.no_prior_voltage_v = Some(v_source.display());
    out.source_implied_quadratic = Some(q_source.display());
    if unqualified_q { return Ok(out); }

    match prior {
        None => out.project(v_source, &q_source),
        Some(q) => match q.intersection(&q_source) {
            None => out.status = CurvatureBoxStatus::IncompatibleCurvature,
            Some(slab) => {
                if slab.lo == q_source.lo && slab.hi == q_source.hi {
                    out.project(v_source, &slab);
                } else {
                    let v = clipped_projection(&target_w, &coeff, y, &slab)
                        .ok_or("intersecting curvature slab had no attained vertex")?;
                    out.project(v, &slab);
                }
            }
        },
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(x: f64) -> [Option<f64>; 2] { [Some(x); 2] }
    fn bounds(f: &CurvatureBoxForecast, low: f64, high: f64) {
        let v = f.voltage_v.as_ref().unwrap();
        assert_eq!((v.lower, v.upper), (ep(low), ep(high)));
    }
    fn run(y: [Option<[f64;2]>;3], q: Option<[f64;2]>) -> CurvatureBoxForecast {
        forecast_fourth_square_curvature_box([1.,2.,3.],4.,-2.,y,q,true,true).unwrap()
    }

    #[test]
    fn clipped_edge_not_at_original_corners_sets_both_sharp_extrema() {
        // Any affine line through the three vertical bands is allowed when q=0.
        // Of the eight original corners, only the constants 0 and 1 remain.
        // The true extrema use (1,1/2,0) and (0,1/2,1), which are not corners.
        let y = [Some([0.,1.]);3];
        let unrestricted = run(y,None);
        bounds(&unrestricted,-3.,4.);
        let linear = run(y,Some([0.,0.]));
        bounds(&linear,-0.5,1.5);
        assert_eq!(unrestricted.voltage_v,linear.no_prior_voltage_v);
        assert_eq!(linear.source_implied_quadratic.unwrap().lower,ep(-1.));
        assert_eq!(linear.feasible_quadratic.unwrap().upper,ep(0.));
        let tangent = run(y, Some([1.,1.5]));
        bounds(&tangent,4.,4.);
        assert_eq!(tangent.feasible_quadratic.unwrap().upper,ep(1.));
        let rejected = run(y, Some([f64::from_bits(1.0_f64.to_bits()+1),2.]));
        assert_eq!(rejected.status,CurvatureBoxStatus::IncompatibleCurvature);
        assert!(rejected.voltage_v.is_none());
        assert_eq!(rejected.score_held_band([4.,4.]).unwrap(),None);
        assert_eq!(rejected.no_prior_voltage_v,unrestricted.voltage_v);
    }

    #[test]
    fn a_zero_width_slab_can_pass_through_the_box_without_any_original_vertex() {
        // q=1/4, so the middle observed ordinate is (left+right)/2 - 1/4.
        // Eliminating it gives held V(4) = -left/2 + 3*right/2 + 3/4.
        let f=run([Some([0.,1.]);3],Some([0.25;2]));
        bounds(&f,0.25,2.25);
        assert_eq!(f.score_held_band([0.25;2]).unwrap(),Some(true));
        assert_eq!(f.score_held_band([2.5,3.]).unwrap(),Some(false));
    }

    #[test]
    fn two_anchors_need_independent_q_and_match_exact_rational_bounds() {
        let run2=|q,qual| forecast_fourth_square_curvature_box([1.,2.,4.],3.,2.,
            [Some([0.,1.]),None,Some([1.,2.])],q,true,qual).unwrap();
        assert_eq!(run2(None,true).status,CurvatureBoxStatus::MissingSupport);
        assert_eq!(run2(Some([0.,0.5]),false).status,CurvatureBoxStatus::UnqualifiedCurvature);
        let f=run2(Some([0.,0.5]),true);
        assert!(f.no_prior_voltage_v.is_none());
        let third=Rat::from_i64(3);
        let lo=Rat::from_i64(-1).div(&third).bracket();
        let hi=Rat::from_i64(5).div(&third).bracket();
        let v=f.voltage_v.as_ref().unwrap();
        assert_eq!((v.lower,v.upper),(lo,hi));
        assert_eq!(f.score_held_band([lo[0].unwrap();2]).unwrap(),Some(false));
        assert_eq!(f.score_held_band([hi[1].unwrap();2]).unwrap(),Some(false));
        assert_eq!(f.score_held_band([lo[0].unwrap(),lo[1].unwrap()]).unwrap(),Some(true));
        for y in [[None,None,None],[Some([2.,3.]),None,None]] {
            assert_eq!(run(y,Some([0.;2])).status,CurvatureBoxStatus::MissingSupport);
        }
    }

    #[test]
    fn distinct_unqualified_or_malformed_inputs_never_yield_a_calibrated_forecast() {
        let y=[Some([0.,1.]);3];
        let f=forecast_fourth_square_curvature_box([1.,2.,3.],4.,1.,y,Some([-1.,1.]),false,true).unwrap();
        assert_eq!(f.status,CurvatureBoxStatus::UnqualifiedDensity);
        assert!(f.no_prior_voltage_v.is_none());
        let uq=forecast_fourth_square_curvature_box([1.,2.,3.],4.,1.,y,Some([0.,0.]),true,false).unwrap();
        assert_eq!(uq.status,CurvatureBoxStatus::UnqualifiedCurvature);
        assert_eq!(uq.no_prior_voltage_v,run(y,None).voltage_v);
        assert!(uq.voltage_v.is_none());
        let none=forecast_fourth_square_curvature_box([1.,2.,3.],4.,1.,y,None,true,false).unwrap();
        assert_eq!(none.status,CurvatureBoxStatus::Projected);
        for sides in [[1.,2.,2.],[1.,2.,4.],[1.,-2.,3.],[0.,2.,3.],[1.,2.,f64::NAN]] {
            assert!(forecast_fourth_square_curvature_box(sides,4.,1.,y,None,true,false).is_err());
        }
        assert!(forecast_fourth_square_curvature_box([1.,2.,3.],4.,f64::INFINITY,y,None,true,false).is_err());
        assert!(forecast_fourth_square_curvature_box([1.,2.,3.],4.,1.,
            [None,None,Some([2.,1.])],None,false,false).is_err());
        assert!(forecast_fourth_square_curvature_box([1.,2.,3.],4.,1.,y,
            Some([0.,f64::NAN]),false,false).is_err());
        assert!(none.score_held_band([2.,1.]).is_err());
    }

    #[test]
    fn side_order_and_unit_change_do_not_change_voltage_when_q_is_transformed() {
        let sides=[1.,2.,3.];
        let y=[Some([-2.,-1.]),Some([1.,1.5]),Some([0.,4.])];
        let q=Some([-2.,-0.5]);
        let base=forecast_fourth_square_curvature_box(sides,4.,-4.,y,q,true,true).unwrap();
        assert_eq!(base.status,CurvatureBoxStatus::Projected);
        for p in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] {
            for fac in [0.5_f64,2.,8.] {
                let f=forecast_fourth_square_curvature_box(p.map(|i| sides[i]*fac),4.*fac,-4.,
                    p.map(|i| y[i]),q.map(|v| v.map(|z| z/(fac*fac))),true,true).unwrap();
                assert_eq!(f.voltage_v,base.voltage_v);
                assert_eq!(f.no_prior_voltage_v,base.no_prior_voltage_v);
            }
        }
    }

    #[test]
    fn independent_polynomial_forward_holds_with_two_or_three_readouts_but_cubic_alias_survives() {
        let sides=[1.,3.,5.];
        for a in [-2.,0.,4.] { for b in [-1.,2.] { for q in [-1.,0.,0.5] {
            for h in [2.,6.] { for skip in 0..4 {
                let law=|l:f64| a+b*l+q*l*l;
                let y=std::array::from_fn(|i| (skip!=i).then(||[law(sides[i])-0.125,law(sides[i])+0.25]));
                let f=forecast_fourth_square_curvature_box(sides,h,-2.,y,Some([q-0.125,q]),true,true).unwrap();
                assert_eq!(f.score_held_band([law(h);2]).unwrap(),Some(true));
            }}
        }}}
        // Same source readings as a zero line; even a true local bound at a
        // single source would not warrant the global quadratic model.
        let f=run([Some([0.;2]);3],Some([0.;2]));
        assert_eq!(f.score_held_band([6.;2]).unwrap(),Some(false));
        assert_eq!((4-1)*(4-2)*(4-3),6);
    }
}
