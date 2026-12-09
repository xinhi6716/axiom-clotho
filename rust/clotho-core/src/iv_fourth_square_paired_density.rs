//! Paired-branch voltage and terminal-power prediction for a fourth square.
//!
//! At one *independently registered*, signed material current density, each
//! branch has its own quadratic terminal voltage as a function of drawn side.
//! The three distinct training squares therefore give identical signed Lagrange
//! weights for both branches of the held square. No assumption of equal branch
//! coefficients, voltage linearity in current, or nominal-area registration is
//! made. No voltage of the held square is used to issue a prediction.
//!
//! At source i, V1 = A_i + C_i and V2 = B_i + C_i when the additive error C_i
//! is certified common to the pair. If that link is not established, two
//! separately variable offsets from the same hard interval are used instead.
//! All remaining intervals form a deterministic product set; neither Gaussian
//! errors nor statistical independence is inferred. The transported pair is
//! exactly (A+C,B+C), with three independent closed scalar intervals A,B,C.
//! Its joint region is the intersection of the marginal voltage strips and
//! the strip for the signed difference B-A. It is generally not a rectangle.
//!
//! Sharpness is conditional on the declared error model and quadratic transfer
//! on each branch. Identical observed means, nearby timestamps, or the same
//! instrument model do not certify a common error realization. The differential
//! is second minus first **voltage** at equal achieved density, not a same-
//! voltage current read window. VI is signed instantaneous terminal power,
//! not access energy, dissipation of a sublayer, or mechanism identification.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// Closed support, displayed with an outward rounding of each endpoint.
/// Inner `None` means that endpoint exceeds finite binary64.
pub type PairedDensityBand = [Option<f64>; 2];

#[derive(Clone, Copy, Debug)]
pub struct PairedDensitySource {
    /// Independently achieved density for first and second branch, respectively.
    pub density_a_m2: [f64; 2],
    /// Voltage components *before* the additive offset interval is applied.
    pub first_component_v: [f64; 2],
    pub second_component_v: [f64; 2],
    /// Bounds on the additive correction to either component, in volts.
    pub offset_v: [f64; 2],
    /// True only if the very same offset acts with equal sign and unit gain
    /// on both readings; otherwise keep two independent hard choices.
    pub common_offset: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairedDensityStatus {
    Projected,
    Unqualified,
    DensityMismatch,
}

#[derive(Clone, Debug, Default)]
pub struct PairedDensityObservation {
    pub first_v: Option<[f64; 2]>,
    pub second_v: Option<[f64; 2]>,
    pub gap_v: Option<[f64; 2]>,
    pub first_power_w: Option<[f64; 2]>,
    pub second_power_w: Option<[f64; 2]>,
    pub gap_power_w: Option<[f64; 2]>,
}

#[derive(Clone, Debug)]
struct Band(Rat, Rat);

impl Band {
    fn zero() -> Self {
        Self(Rat::from_i64(0), Rat::from_i64(0))
    }

    fn parse(v: [f64; 2]) -> Result<Self, String> {
        if !v.iter().all(|x| x.is_finite()) || v[0] > v[1] {
            return Err("voltage and power bands must be finite, ordered and closed".into());
        }
        Ok(Self(Rat::from_f64(v[0]), Rat::from_f64(v[1])))
    }

    fn plus(&self, b: &Self) -> Self {
        Self(self.0.add(&b.0), self.1.add(&b.1))
    }

    fn minus(&self, b: &Self) -> Self {
        Self(self.0.sub(&b.1), self.1.sub(&b.0))
    }

    fn scale(&self, w: &Rat) -> Self {
        if w.sign() == Ordering::Less {
            Self(self.1.mul(w), self.0.mul(w))
        } else {
            Self(self.0.mul(w), self.1.mul(w))
        }
    }

    fn clipped(&self, b: &Self) -> Option<Self> {
        let lo = self.0.clone().max(b.0.clone());
        let hi = self.1.clone().min(b.1.clone());
        (lo <= hi).then_some(Self(lo, hi))
    }

    fn display(&self) -> PairedDensityBand {
        [self.0.bracket()[0], self.1.bracket()[1]]
    }
}

#[derive(Clone, Debug)]
struct Frozen {
    // Exact strips in axes x, y and d=y-x. Together these define the entire
    // two-dimensional projected region, not merely three marginal forecasts.
    strips: [Band; 3],
    current: Option<Rat>,
}

#[derive(Clone, Debug)]
pub struct PairedDensityForecast {
    pub status: PairedDensityStatus,
    pub first_v: Option<PairedDensityBand>,
    pub second_v: Option<PairedDensityBand>,
    /// Voltage on the registered second branch minus voltage on the first.
    pub gap_v: Option<PairedDensityBand>,
    /// Same marginal reads with *all* pair links removed, as a comparison.
    pub independent_gap_v: Option<PairedDensityBand>,
    pub first_power_w: Option<PairedDensityBand>,
    pub second_power_w: Option<PairedDensityBand>,
    pub gap_power_w: Option<PairedDensityBand>,
    frozen: Option<Frozen>,
}

impl PairedDensityForecast {
    fn hold(status: PairedDensityStatus) -> Self {
        Self {
            status, first_v: None, second_v: None, gap_v: None,
            independent_gap_v: None, first_power_w: None, second_power_w: None,
            gap_power_w: None, frozen: None,
        }
    }

    /// Whether **one pair** of held voltages is compatible with every supplied
    /// bound, including signed power at the same frozen held current. No
    /// refitting; scoring uses exact strips, never the outward display. With
    /// no held current, a power-bound query stays unresolved unless the known
    /// voltage constraints alone already exclude all pairs.
    pub fn score(&self, obs: &PairedDensityObservation) -> Result<Option<bool>, String> {
        let vb = [obs.first_v, obs.second_v, obs.gap_v];
        let pb = [obs.first_power_w, obs.second_power_w, obs.gap_power_w];
        if vb.iter().chain(&pb).all(Option::is_none) {
            return Err("supply at least one registered held voltage or power band".into());
        }
        let volt: Vec<_> = vb.iter().map(|v| v.map(Band::parse).transpose())
            .collect::<Result<_, _>>()?;
        let power: Vec<_> = pb.iter().map(|v| v.map(Band::parse).transpose())
            .collect::<Result<_, _>>()?;
        let Some(f) = &self.frozen else { return Ok(None) };
        let mut strips = f.strips.clone();
        let mut missing_current = false;
        for i in 0..3 {
            if let Some(v) = &volt[i] {
                let Some(b) = strips[i].clipped(v) else { return Ok(Some(false)) };
                strips[i] = b;
            }
            if let Some(p) = &power[i] {
                match &f.current {
                    None => missing_current = true,
                    Some(k) if k.sign() == Ordering::Equal => {
                        if p.clipped(&Band::zero()).is_none() { return Ok(Some(false)); }
                    }
                    Some(k) => {
                        let v = p.scale(&Rat::from_i64(1).div(k));
                        let Some(b) = strips[i].clipped(&v) else { return Ok(Some(false)) };
                        strips[i] = b;
                    }
                }
            }
        }
        // For x in X, y in Y, the attainable y-x is the entire closed Y-X.
        // Intersect it with the transported and observed difference strip.
        if strips[1].minus(&strips[0]).clipped(&strips[2]).is_none() {
            Ok(Some(false))
        } else if missing_current {
            Ok(None)
        } else {
            Ok(Some(true))
        }
    }
}

/// Issue forecasts for two named, ordered and repeatable branches, across
/// three training geometries and a different drawn square. `qualified` attests
/// separate matching of each branch's protocol/state across sizes, common
/// measurement plane, independent actual-density registration, and validity
/// of quadratic geometry transfer on each branch. All six provided densities
/// must match the query exactly; no interpolation or near-equality tolerance.
/// This call cannot establish those experimental conditions from three sizes.
///
/// An optional **independently registered** signed held terminal current
/// converts both voltages at that same density into terminal power. It must not
/// be inferred from nominal side or a held voltage. Nonzero current and density
/// must agree in sign (positive finite effective area). At an actually matched
/// zero density the current is zero even without an area. Absence of current at
/// nonzero density does not prevent a voltage forecast.
pub fn forecast_fourth_square_paired_density(
    train_sides: [f64; 3],
    held_side: f64,
    query_density_a_m2: f64,
    held_current_a: Option<f64>,
    sources: [PairedDensitySource; 3],
    qualified: bool,
) -> Result<PairedDensityForecast, String> {
    let all_sides = [train_sides[0], train_sides[1], train_sides[2], held_side];
    for (i, &s) in all_sides.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 || all_sides[..i].contains(&s) {
            return Err("three training sides and the held side must be distinct, finite and positive".into());
        }
    }
    if !query_density_a_m2.is_finite() ||
        sources.iter().any(|s| !s.density_a_m2.iter().all(|v| v.is_finite())) {
        return Err("all actual signed densities must be finite".into());
    }
    if let Some(i) = held_current_a {
        if !i.is_finite() || (i == 0.0) != (query_density_a_m2 == 0.0) ||
            (i != 0.0 && i.is_sign_negative() != query_density_a_m2.is_sign_negative()) {
            return Err("registered held current and density must agree in sign and at zero".into());
        }
    }
    let bands: Vec<_> = sources.iter().map(|s| -> Result<_, String> {
        Ok((Band::parse(s.first_component_v)?, Band::parse(s.second_component_v)?,
            Band::parse(s.offset_v)?))
    }).collect::<Result<_, _>>()?;
    if !qualified { return Ok(PairedDensityForecast::hold(PairedDensityStatus::Unqualified)); }
    if sources.iter().any(|s| s.density_a_m2.iter().any(|v| *v != query_density_a_m2)) {
        return Ok(PairedDensityForecast::hold(PairedDensityStatus::DensityMismatch));
    }

    let sides = train_sides.map(Rat::from_f64);
    let h = Rat::from_f64(held_side);
    let (mut a, mut b, mut common) = (Band::zero(), Band::zero(), Band::zero());
    for (i, (x, y, offset)) in bands.iter().enumerate() {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let w = h.sub(&sides[j]).mul(&h.sub(&sides[k]))
            .div(&sides[i].sub(&sides[j]).mul(&sides[i].sub(&sides[k])));
        let c = offset.scale(&w);
        a = a.plus(&x.scale(&w));
        b = b.plus(&y.scale(&w));
        if sources[i].common_offset {
            common = common.plus(&c);
        } else {
            a = a.plus(&c);
            b = b.plus(&c);
        }
    }
    let x = a.plus(&common);
    let y = b.plus(&common);
    let d = b.minus(&a);
    let independent = y.minus(&x);
    let current = if query_density_a_m2 == 0.0 { Some(Rat::from_i64(0)) }
                  else { held_current_a.map(Rat::from_f64) };
    let p = |v: &Band| current.as_ref().map(|k| v.scale(k).display());
    Ok(PairedDensityForecast {
        status: PairedDensityStatus::Projected,
        first_v: Some(x.display()), second_v: Some(y.display()), gap_v: Some(d.display()),
        independent_gap_v: Some(independent.display()), first_power_w: p(&x),
        second_power_w: p(&y), gap_power_w: p(&d),
        frozen: Some(Frozen { strips: [x, y, d], current }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(j: f64) -> PairedDensitySource {
        PairedDensitySource {
            density_a_m2: [j; 2], first_component_v: [1.; 2],
            second_component_v: [3.; 2], offset_v: [-2., 2.], common_offset: true,
        }
    }

    fn run(rows: [PairedDensitySource; 3], j: f64, current: Option<f64>) -> PairedDensityForecast {
        forecast_fourth_square_paired_density([1., 2., 3.], 4., j, current, rows, true).unwrap()
    }

    fn output(lo: f64, hi: f64) -> Option<PairedDensityBand> { Some([Some(lo), Some(hi)]) }

    #[test]
    fn shared_offsets_cancel_for_spread_not_absolute_reads_or_power() {
        // Exact weights 1, -3, 3. Seven times the per-reading hard half-width.
        let f = run([row(-1.); 3], -1., Some(-2.));
        assert_eq!(f.status, PairedDensityStatus::Projected);
        assert_eq!(f.first_v, output(-13., 15.));
        assert_eq!(f.second_v, output(-11., 17.));
        assert_eq!(f.gap_v, output(2., 2.));
        assert_eq!(f.independent_gap_v, output(-26., 30.));
        assert_eq!(f.first_power_w, output(-30., 26.));
        assert_eq!(f.second_power_w, output(-34., 22.));
        assert_eq!(f.gap_power_w, output(-4., -4.));
        let corner = PairedDensityObservation {
            first_v: Some([-13.; 2]), second_power_w: Some([-34.; 2]), ..Default::default()
        };
        assert_eq!(f.score(&corner).unwrap(), Some(false));
        assert_eq!(f.score(&PairedDensityObservation { first_power_w: Some([26.; 2]),
            second_v: Some([-11.; 2]), gap_v: Some([2.; 2]), ..Default::default() }).unwrap(),
            Some(true));
    }

    #[test]
    fn only_proven_common_components_cancel() {
        let mut rows = [row(1.); 3];
        rows[1].common_offset = false;
        let f = run(rows, 1., Some(4.));
        // Middle row has |weight|=3: difference error [-4,4] becomes [-12,12].
        assert_eq!(f.gap_v, output(-10., 14.));
        assert_eq!(f.gap_power_w, output(-40., 56.));
        let g = run(rows.map(|mut r| { r.common_offset = false; r }), 1., Some(4.));
        assert_eq!(g.gap_v, g.independent_gap_v);
        assert_eq!(f.first_v, g.first_v);
        assert_eq!(f.second_v, g.second_v);
        // Shared but opposite component shifts do not cancel.
        rows[0].first_component_v = [5., 7.];
        rows[0].second_component_v = [-5., -3.];
        assert_eq!(run(rows, 1., None).gap_v, output(-24., 4.));
    }

    #[test]
    fn achieved_density_mismatch_or_unqualified_never_issues_fake_paired_gap() {
        let mut rows = [row(1.); 3];
        rows[1].density_a_m2[1] = f64::from_bits(1.0f64.to_bits() - 1);
        let f = run(rows, 1., Some(2.));
        assert_eq!(f.status, PairedDensityStatus::DensityMismatch);
        assert_eq!(f.first_v, None);
        assert_eq!(f.score(&PairedDensityObservation { gap_v: Some([0.; 2]),
            ..Default::default() }).unwrap(), None);
        let u = forecast_fourth_square_paired_density([1., 2., 3.], 4., 1., None, [row(1.);3], false).unwrap();
        assert_eq!(u.status, PairedDensityStatus::Unqualified);
        assert_eq!(u.gap_v, None);
    }

    #[test]
    fn missing_current_holds_only_power_and_cannot_hide_voltage_contradiction() {
        let f = run([row(1.); 3], 1., None);
        assert_eq!(f.gap_v, output(2., 2.));
        assert_eq!(f.first_power_w, None);
        let mut o = PairedDensityObservation { first_power_w: Some([8.; 2]), gap_v: Some([2.; 2]),
                                              ..Default::default() };
        assert_eq!(f.score(&o).unwrap(), None);
        o.gap_v = Some([3.; 2]);
        assert_eq!(f.score(&o).unwrap(), Some(false));
        o.first_power_w = None;
        o.gap_v = Some([2.; 2]);
        assert_eq!(f.score(&o).unwrap(), Some(true));

        let z = run([row(0.); 3], 0., None);
        assert_eq!(z.first_power_w, output(0., 0.));
        assert_eq!(z.score(&PairedDensityObservation { gap_power_w: Some([-1., 0.]),
                                                    ..Default::default() }).unwrap(), Some(true));
        assert_eq!(z.score(&PairedDensityObservation { second_power_w: Some([1., 2.]),
                                                    ..Default::default() }).unwrap(), Some(false));
    }

    #[test]
    fn equal_branch_law_transports_offsets_and_quadratic_voltages_in_every_order() {
        let sides = [1., 3., 7.];
        for j in [-2., 1.] {
            for held in [2., 5., 8.] {
                let v1 = |s: f64| 2. + j * s + s * s;
                let v2 = |s: f64| -3. - 2. * j * s + 4. * s * s;
                let rs = sides.map(|s| PairedDensitySource { density_a_m2: [j;2],
                    first_component_v: [v1(s) - s;2], second_component_v: [v2(s) - s;2],
                    offset_v: [s;2], common_offset: true });
                for order in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] {
                    let f = forecast_fourth_square_paired_density(order.map(|i| sides[i]), held, j,
                        Some(j * 16.), order.map(|i| rs[i]), true).unwrap();
                    assert_eq!(f.first_v, output(v1(held), v1(held)));
                    assert_eq!(f.second_v, output(v2(held), v2(held)));
                    let d = v2(held) - v1(held);
                    assert_eq!(f.gap_v, output(d, d));
                    assert_eq!(f.gap_power_w, output(j * 16. * d, j * 16. * d));
                }
            }
        }
    }

    #[test]
    fn simultaneous_held_score_agrees_with_constructive_independent_grid() {
        // Only the first source varies (w=1). Enumerate A in [-1,2], B in
        // [0,2], C in [-2,1]. Integer endpoints/coefficients guarantee an
        // integer witness for every feasible *integer* held pair: eligible C
        // is an intersection of intervals with integer endpoints.
        let mut rows = [PairedDensitySource { density_a_m2: [-1.;2], first_component_v: [0.;2],
            second_component_v: [0.;2], offset_v: [0.;2], common_offset: true };3];
        rows[0].first_component_v = [-1.,2.];
        rows[0].second_component_v = [0.,2.];
        rows[0].offset_v = [-2.,1.];
        let f = run(rows, -1., Some(-2.));
        for x in -4..=4 { for y in -4..=4 { for lo in -4..=4 {
            let expected = (-2..=1).any(|c| (-1..=2).contains(&(x-c)) &&
                (0..=2).contains(&(y-c)) && (lo..=lo+2).contains(&(y-x)));
            let ob = PairedDensityObservation { first_v: Some([f64::from(x);2]),
                second_power_w: Some([f64::from(-2*y);2]), gap_v: Some([f64::from(lo),
                    f64::from(lo+2)]), ..Default::default() };
            assert_eq!(f.score(&ob).unwrap(), Some(expected), "x={x},y={y},lo={lo}");
        }}}
    }

    #[test]
    fn neither_outward_neighbor_of_one_third_is_an_exact_witness() {
        let mut rows = [PairedDensitySource { density_a_m2: [1.;2], first_component_v: [0.;2],
            second_component_v: [0.;2], offset_v: [0.;2], common_offset: true };3];
        rows[2].second_component_v = [1.;2];
        let f = forecast_fourth_square_paired_density([1., 2., 4.], 3., 1., None, rows, true).unwrap();
        let [lo, hi] = f.gap_v.unwrap().map(Option::unwrap);
        assert_eq!(lo.to_bits()+1, hi.to_bits());
        for (bounds, expected) in [([lo,lo], false),([hi,hi], false),([lo,hi], true)] {
            assert_eq!(f.score(&PairedDensityObservation { gap_v: Some(bounds),
                ..Default::default() }).unwrap(), Some(expected));
        }
    }

    #[test]
    fn rejects_invalid_geometry_bands_densities_and_signed_current() {
        let rows = [row(1.);3];
        for (j,h,i) in [(1.,3.,None),(1.,0.,None),(1.,4.,Some(-1.)),(1.,4.,Some(0.)),
                        (0.,4.,Some(1.)),(1.,4.,Some(f64::NAN)),(f64::INFINITY,4.,None)] {
            assert!(forecast_fourth_square_paired_density([1.,2.,3.],h,j,i,rows,true).is_err());
        }
        for bad in [[2.,1.],[f64::NAN,1.],[0.,f64::INFINITY]] {
            let mut r = rows;
            r[2].offset_v = bad;
            assert!(forecast_fourth_square_paired_density([1.,2.,3.],4.,1.,None,r,false).is_err());
        }
        let mut r = rows; r[0].density_a_m2[1] = f64::NAN;
        assert!(forecast_fourth_square_paired_density([1.,2.,3.],4.,1.,None,r,true).is_err());
        let f = run(rows, 1., None);
        assert!(f.score(&PairedDensityObservation::default()).is_err());
        assert!(f.score(&PairedDensityObservation { first_power_w: Some([f64::NAN;2]),
            ..Default::default() }).is_err());
    }
}
