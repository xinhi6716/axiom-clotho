//! Sharp tick-four support for one common-loading, offset-corrected fixture.
//! The true rates and prior monitor values vary jointly over the supplied
//! closed Cartesian box. This module does not estimate or identify those rates.
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

pub type Fraction = [i64; 2];
pub type Band = [Fraction; 2];

#[derive(Debug, PartialEq, Eq)]
pub struct Endpoint {
    pub rates_cf: [Exact; 2],
    pub reference_cf: [Exact; 2],
    pub amplitudes_cf: [Exact; 2],
    pub fifth_fixture_cf: Exact,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Bounded {
    pub fifth_fixture_bounds_cf: [Exact; 2],
    /// Same observations, same marginal bounds for the two recurrence
    /// coefficients, but coefficient dependence is deliberately discarded.
    pub independent_coeff_bounds_cf: [Exact; 2],
    /// In interval order, each containing a single feasible realization.
    pub endpoint_witnesses: [Endpoint; 2],
}

#[derive(Debug, PartialEq, Eq)]
pub enum Support {
    HoldOverlappingRates,
    Bounded(Box<Bounded>),
}

fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn rational([p, q]: Fraction) -> Result<Rat, &'static str> {
    if q <= 0 {
        return Err("fraction denominator must be positive");
    }
    Ok(n(p).div(&n(q)))
}
fn closed([lo, hi]: Band) -> Result<[Rat; 2], &'static str> {
    let b = [rational(lo)?, rational(hi)?];
    if b[0] > b[1] {
        return Err("hard band must be ascending");
    }
    Ok(b)
}
fn sq(x: &Rat) -> Rat {
    x.mul(x)
}

struct Corner<'a> {
    r: &'a Rat,
    s: &'a Rat,
    m0: &'a Rat,
    m2: &'a Rat,
    value: Rat,
}
impl Corner<'_> {
    fn witness(&self) -> Endpoint {
        let (a, b) = (sq(self.r), sq(self.s));
        let d = b.sub(&a); // disjoint intervals guarantee d != 0
        let amp_a = b.mul(self.m0).sub(self.m2).div(&d);
        let amp_b = self.m2.sub(&a.mul(self.m0)).div(&d);
        Endpoint {
            rates_cf: [cf(self.r), cf(self.s)],
            reference_cf: [cf(self.m0), cf(self.m2)],
            amplitudes_cf: [cf(&amp_a), cf(&amp_b)],
            fifth_fixture_cf: cf(&self.value),
        }
    }
}

/// `rates` are per one uniform tick (not per two ticks); reference truth
/// bands are in tick order [0, 2]. Signed amplitudes are unrestricted.
/// For positive disjoint rate bands every box point admits a unique signed
/// amplitude pair. In (r^2,s^2,m0,m2) the recurrence is multi-affine, so
/// endpoint trials suffice. Continuity on the box gives every intermediate
/// value. This is a fixture-support forecast, not a held DUT prediction.
pub fn fifth_fixture_support(
    rates: [Band; 2],
    reference: [Band; 2],
) -> Result<Support, &'static str> {
    let (ra, rb) = (closed(rates[0])?, closed(rates[1])?);
    if [&ra, &rb].iter().any(|b| b[0] <= n(0) || b[1] >= n(1)) {
        return Err("decay ratios must lie strictly between zero and one");
    }
    if ra[0] <= rb[1] && rb[0] <= ra[1] {
        return Ok(Support::HoldOverlappingRates);
    }
    let (m0, m2) = (closed(reference[0])?, closed(reference[1])?);
    let mut corners = Vec::with_capacity(16);
    for r in &ra {
        for s in &rb {
            let (a, b) = (sq(r), sq(s));
            let (u, v) = (a.add(&b), a.mul(&b));
            for x in &m0 {
                for y in &m2 {
                    corners.push(Corner {
                        r,
                        s,
                        m0: x,
                        m2: y,
                        value: u.mul(y).sub(&v.mul(x)),
                    });
                }
            }
        }
    }
    let lo = corners.iter().min_by(|a, b| a.value.cmp(&b.value)).unwrap();
    let hi = corners.iter().max_by(|a, b| a.value.cmp(&b.value)).unwrap();
    // Positive squared rates make the marginal coefficient extrema monotone.
    let range = |combine: fn(&Rat, &Rat) -> Rat| {
        [
            combine(&sq(&ra[0]), &sq(&rb[0])),
            combine(&sq(&ra[1]), &sq(&rb[1])),
        ]
    };
    let (u, v) = (range(Rat::add), range(Rat::mul));
    // u and v are positive, so the independent comparator's min uses m2_lo
    // and m0_hi and max uses m2_hi and m0_lo, also for signed/zero readings.
    let scale_min = |b: &[Rat; 2], x: &Rat| b[0].mul(x).min(b[1].mul(x));
    let scale_max = |b: &[Rat; 2], x: &Rat| b[0].mul(x).max(b[1].mul(x));
    let ind_lo = scale_min(&u, &m2[0]).sub(&scale_max(&v, &m0[1]));
    let ind_hi = scale_max(&u, &m2[1]).sub(&scale_min(&v, &m0[0]));
    Ok(Support::Bounded(Box::new(Bounded {
        fifth_fixture_bounds_cf: [cf(&lo.value), cf(&hi.value)],
        independent_coeff_bounds_cf: [cf(&ind_lo), cf(&ind_hi)],
        endpoint_witnesses: [lo.witness(), hi.witness()],
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(p: i64, q: i64) -> Fraction {
        [p, q]
    }
    fn p(p: i64, q: i64) -> Band {
        [f(p, q), f(p, q)]
    }
    fn ex(p: i64, q: i64) -> Exact {
        cf(&rational(f(p, q)).unwrap())
    }
    const R: [Band; 2] = [[[1, 4], [1, 2]], [[5, 8], [3, 4]]];
    fn bounded(rr: [Band; 2], mm: [Band; 2]) -> Box<Bounded> {
        match fifth_fixture_support(rr, mm).unwrap() {
            Support::Bounded(b) => b,
            _ => panic!("expected disjoint"),
        }
    }
    #[test]
    fn sign_is_certified_only_by_joint_rates() {
        let b = bounded(R, [p(1, 1), p(1, 4)]);
        assert_eq!(b.fifth_fixture_bounds_cf, [ex(1, 16), ex(31, 256)]);
        assert_eq!(b.independent_coeff_bounds_cf, [ex(-7, 256), ex(183, 1024)]);
        // At r^2=1/4 the s amplitude vanishes for these readouts.
        assert_eq!(b.endpoint_witnesses[0].amplitudes_cf, [ex(1, 1), ex(0, 1)]);
        assert_eq!(b.endpoint_witnesses[1].rates_cf, [ex(1, 4), ex(3, 4)]);
        assert_eq!(b.endpoint_witnesses[1].amplitudes_cf, [ex(5, 8), ex(3, 8)]);
    }
    #[test]
    fn signed_nonpoint_bands_and_rate_permutation() {
        let m = [[[1, 1], [2, 1]], [[-2, 1], [-1, 1]]];
        let b = bounded(R, m);
        let swapped = bounded([R[1], R[0]], m);
        assert_eq!(b.fifth_fixture_bounds_cf, swapped.fifth_fixture_bounds_cf);
        // Both terms are negative; both extrema use matching rate endpoints.
        assert_eq!(b.independent_coeff_bounds_cf, b.fifth_fixture_bounds_cf);
        assert_eq!(b.fifth_fixture_bounds_cf, [ex(-61, 32), ex(-489, 1024)]);
        // Check each signed amplitude at both extrema independently.
        for w in &b.endpoint_witnesses {
            assert!(w.amplitudes_cf[0].0 != w.amplitudes_cf[1].0);
        }
    }
    #[test]
    fn no_rate_uncertainty_and_zero_read_are_allowed() {
        let rr = [p(1, 4), p(3, 4)];
        let b = bounded(rr, [p(2, 1), p(5, 8)]);
        assert_eq!(b.fifth_fixture_bounds_cf, [ex(41, 128), ex(41, 128)]);
        assert_eq!(b.independent_coeff_bounds_cf, b.fifth_fixture_bounds_cf);
        let z = bounded(R, [p(0, 1), p(0, 1)]);
        assert_eq!(z.fifth_fixture_bounds_cf, [ex(0, 1), ex(0, 1)]);
    }
    #[test]
    fn touching_nested_and_unknown_distinction() {
        let m = [p(1, 1), p(1, 4)];
        for rr in [[R[0], R[0]], [R[0], [[1, 2], [3, 4]]], [R[0], p(1, 3)]] {
            assert_eq!(
                fifth_fixture_support(rr, m),
                Ok(Support::HoldOverlappingRates)
            );
        }
        for rr in [
            [p(0, 1), R[1]],
            [p(1, 1), R[1]],
            [p(1, 0), R[1]],
            [[[1, 2], [1, 4]], R[1]],
        ] {
            assert!(fifth_fixture_support(rr, m).is_err());
        }
        assert!(fifth_fixture_support(R, [p(1, 1), [[2, 1], [1, 1]]]).is_err());
    }
}
