//! Conservative binary64 geometry for a uniform rectangular edge displacement.
//!
//! With nominal sides `w,h` and the same edge displacement `d` on each side,
//! the signed algebraic area is `(w+2d)(h+2d) = A + dP + 4d²`.
//! An area or perimeter interval need not establish that *both* as-built
//! sides are positive. Even a positive algebraic area does not establish this
//! (both sides might be negative). The caller owns the applicability check:
//! these functions do not infer a rectangle, enforce side positivity, clip
//! either area's support to zero, or certify fabrication/metrology.
//!
//! Each input endpoint denotes the represented real number, not an assumed
//! centre with an implicit measurement error. Boxes are independent except
//! for the explicitly shared displacement. Outputs enclose the real result;
//! invalid intervals and operations without a finite enclosure return Err,
//! never a clipped finite result. Keep such a case unresolved (HOLD).

use std::cmp::Ordering;

/// Nominal area (µm²) and perimeter (µm) as closed intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveGeometry {
    pub area_um2: [f64; 2],
    pub perimeter_um: [f64; 2],
}

type Box2 = [f64; 2];
type BoundsResult = Result<Box2, String>;

fn checked(x: Box2, label: &str) -> Result<Box2, String> {
    if x[0].is_finite() && x[1].is_finite() && x[0] <= x[1] {
        Ok(x)
    } else {
        Err(format!("{label} must be a finite ordered interval"))
    }
}

fn geometry(g: EffectiveGeometry) -> Result<(), String> {
    checked(g.area_um2, "nominal area")?;
    checked(g.perimeter_um, "nominal perimeter")?;
    Ok(())
}

fn next_up(x: f64) -> f64 {
    if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

// cmp compares the *exact* result to the round-to-nearest approximation.
fn directed(y: f64, cmp: Ordering) -> BoundsResult {
    if !y.is_finite() {
        return Err("binary64 operation has no finite enclosure".to_owned());
    }
    let (lo, hi) = match cmp {
        Ordering::Less => (-next_up(-y), y),
        Ordering::Equal => (y, y),
        Ordering::Greater => (y, next_up(y)),
    };
    if !lo.is_finite() || !hi.is_finite() {
        return Err("outward binary64 endpoint is not finite".to_owned());
    }
    Ok([if lo == 0.0 { 0.0 } else { lo }, if hi == 0.0 { 0.0 } else { hi }])
}

fn sum_ends(a: f64, b: f64) -> BoundsResult {
    let y = a + b;
    if !y.is_finite() {
        return Err("binary64 sum has no finite enclosure".to_owned());
    }
    // FastTwoSum: with |p| >= |q|, q-(y-p) recovers the exact signed
    // rounding residual of finite RN addition (including gradual underflow).
    let (p, q) = if a.abs() >= b.abs() { (a,b) } else { (b,a) };
    let err = q - (y - p);
    directed(y, if err < 0.0 { Ordering::Less } else if err > 0.0 { Ordering::Greater } else { Ordering::Equal })
}

// Positive finite binary64 = significand * 2^exponent, including subnormals.
fn dyadic(x: f64) -> (u128, i32) {
    let bits = x.abs().to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if biased == 0 { (frac as u128, -1074) } else {
        (((1_u64 << 52) | frac) as u128, biased - 1023 - 52)
    }
}

// Compare two strictly positive dyadics; their significands fit in u128.
// Compare top-bit exponent first and normalize integers only on a tie.
// No intermediate float/FMA residual can underflow and hide a product error.
fn cmp_dyadic(a: u128, ea: i32, b: u128, eb: i32) -> Ordering {
    debug_assert!(a != 0 && b != 0);
    let za = a.leading_zeros();
    let zb = b.leading_zeros();
    (ea + 127 - za as i32)
        .cmp(&(eb + 127 - zb as i32))
        .then_with(|| (a << za).cmp(&(b << zb)))
}

fn product_ends(a: f64, b: f64) -> BoundsResult {
    if a == 0.0 || b == 0.0 {
        return Ok([0.0; 2]);
    }
    let y = a*b;
    if !y.is_finite() {
        return Err("binary64 product has no finite enclosure".to_owned());
    }
    let abs_cmp = if y == 0.0 { Ordering::Greater } else {
        let (sa, ea) = dyadic(a);
        let (sb, eb) = dyadic(b);
        let (sy, ey) = dyadic(y);
        cmp_dyadic(sa*sb, ea+eb, sy, ey)
    };
    directed(y, if a.is_sign_negative() != b.is_sign_negative() { abs_cmp.reverse() } else { abs_cmp })
}

fn sum(a: Box2, b: Box2) -> BoundsResult {
    Ok([sum_ends(a[0], b[0])?[0], sum_ends(a[1], b[1])?[1]])
}

fn neg(a: Box2) -> Box2 { [-a[1], -a[0]] }

/// Outward bounds for the signed product of two independent closed boxes.
/// For singleton inputs, endpoints are the exact adjacent binary64 bounds.
pub fn outward_product(a: [f64;2], b: [f64;2]) -> Result<[f64;2],String> {
    checked(a, "first multiplicand")?;
    checked(b, "second multiplicand")?;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for x in a {
        for y in b {
            let r = product_ends(x, y)?;
            lo = lo.min(r[0]);
            hi = hi.max(r[1]);
        }
    }
    Ok([lo, hi])
}

/// Tight outward bounds for the signed difference of two independent boxes.
pub fn outward_difference(a: [f64;2], b: [f64;2]) -> Result<[f64;2],String> {
    checked(a,"minuend")?;
    checked(b,"subtrahend")?;
    sum(a,neg(b))
}

// d*(P+4d) at one endpoint. Factorization preserves exact cancellation
// when the represented P+4d is zero, rather than padding two squares.
fn endpoint(p: f64, d: f64) -> BoundsResult {
    let inner = sum([p;2],product_ends(4.0,d)?)?;
    outward_product([d;2],inner)
}

/// Enclose A+dP+4d² on the supplied box; retain negative algebraic support.
/// For each P endpoint, consider the endpoints of d and the stationary point
/// -P/8 of the convex quadratic, if attainable. Directed rounding can also
/// admit a stationary point just outside the interval, a safe relaxation.
pub fn effective_area_bounds(g: EffectiveGeometry, delta_um:[f64;2]) -> Result<[f64;2],String> {
    geometry(g)?;
    let d = checked(delta_um,"edge displacement")?;
    if d == [0.0; 2] {
        return Ok(g.area_um2);
    }
    let (mut lo,mut hi) = (f64::INFINITY,f64::NEG_INFINITY);
    // For each fixed d the expression is affine in P, so no other P values
    // are needed for the extrema over independent input boxes.
    for p in g.perimeter_um {
        for de in d {
            let r = endpoint(p,de)?;
            lo = lo.min(r[0]);
            hi = hi.max(r[1]);
        }
        let vertex = product_ends(-p,0.125)?;
        if vertex[0] <= d[1] && d[0] <= vertex[1] {
            // q(-p/8) = -(p/4)^2. Scale before squaring; lower bound
            // uses the largest possible squared magnitude, including ties.
            let t = product_ends(p.abs(),0.25)?[1];
            lo = lo.min(-product_ends(t,t)?[1]);
        }
    }
    sum(g.area_um2,[lo,hi])
}

/// With identical d in both devices the 4d² terms cancel *algebraically*.
/// Compute (Aj-Ak) + d(Pj-Pk), never subtract independently ranged areas.
/// Equal non-singleton A/P boxes for two devices do not assert correlation.
pub fn effective_area_difference(j: EffectiveGeometry,k: EffectiveGeometry,delta_um:[f64;2]) -> Result<[f64;2],String> {
    geometry(j)?;
    geometry(k)?;
    let d = checked(delta_um,"edge displacement")?;
    let da = outward_difference(j.area_um2,k.area_um2)?;
    if d == [0.0; 2] {
        return Ok(da);
    }
    let dp = outward_difference(j.perimeter_um,k.perimeter_um)?;
    sum(da,outward_product(d,dp)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(a:[f64;2],p:[f64;2]) -> EffectiveGeometry {
        EffectiveGeometry { area_um2:a,perimeter_um:p }
    }

    #[test]
    fn products_are_signed_and_include_zero() {
        assert_eq!(outward_product([-3.,2.],[-4.,5.]).unwrap(),[-15.,12.]);
        assert_eq!(outward_product([0.,0.],[-f64::MAX,f64::MAX]).unwrap(),[0.,0.]);
        assert_eq!(outward_product([-2.;2],[3.;2]).unwrap(),[-6.;2]);
    }

    #[test]
    fn directed_product_distinguishes_hidden_roundoff_and_tiny_results() {
        let u = f64::from_bits(1.0f64.to_bits()+1);
        let x = u*u; // Missing positive residual 2^-104.
        assert_eq!(outward_product([u;2],[u;2]).unwrap(),[x,next_up(x)]);
        assert_eq!(outward_product([-u;2],[u;2]).unwrap(),[-next_up(x),-x]);
        let t = f64::from_bits(1);
        assert_eq!(outward_product([t;2],[0.5;2]).unwrap(),[0.,t]);
        assert_eq!(outward_product([-t;2],[0.5;2]).unwrap(),[-t,0.]);
        assert_eq!(outward_product([t;2],[1.5;2]).unwrap(),[t,2.*t]);
        assert_eq!(outward_product([-t;2],[1.5;2]).unwrap(),[-2.*t,-t]);
    }

    #[test]
    fn exact_addition_residual_survives_cancellation_and_extreme_scale() {
        let t = f64::from_bits(1);
        assert_eq!(outward_difference([1.;2],[t;2]).unwrap(),[-next_up(-1.),1.]);
        assert_eq!(outward_difference([-1.;2],[t;2]).unwrap(),[-next_up(1.),-1.]);
        assert_eq!(outward_difference([f64::MAX;2],[f64::MAX;2]).unwrap(),[0.;2]);
        assert!(outward_difference([f64::MAX;2],[-t;2]).is_err());
        assert!(outward_difference([-f64::MAX;2],[t;2]).is_err());
    }

    #[test]
    fn rectangular_quadratic_uses_the_interior_vertex_and_does_not_clip() {
        // 4x2 nominal: at d=-1.5, (w+2d)(h+2d) is -1. At d=-3 both
        // sides are negative and their product is +8: not a physical pass.
        let rect=g([8.;2],[12.;2]);
        assert_eq!(effective_area_bounds(rect,[-3.,-1.]).unwrap(),[-1.,8.]);
        assert_eq!(effective_area_bounds(rect,[-3.;2]).unwrap(),[8.;2]);
        assert_eq!(effective_area_bounds(rect,[0.;2]).unwrap(),[8.;2]);
        assert_eq!(effective_area_bounds(g([5.,7.],[10.,12.]),[-0.5,1.]).unwrap(),[0.,23.]);
    }

    #[test]
    fn difference_cancels_shared_square_exactly_but_not_independent_box_width() {
        let j=g([20.;2],[18.;2]);
        let k=g([17.;2],[20.;2]);
        assert_eq!(effective_area_difference(j,k,[-0.5,1.]).unwrap(),[1.,4.]);
        assert_eq!(effective_area_difference(k,j,[-0.5,1.]).unwrap(),[-4.,-1.]);
        assert_eq!(effective_area_difference(j,j,[-1e300,1e300]).unwrap(),[0.;2]);
        assert!(effective_area_bounds(j,[-1e300,1e300]).is_err());
        let uncertain=g([9.,11.],[12.;2]);
        assert_eq!(effective_area_difference(uncertain,uncertain,[-3.,7.]).unwrap(),[-2.,2.]);
    }

    #[test]
    fn zero_displacement_is_an_identity_even_when_unused_perimeter_arithmetic_overflows() {
        let tiny = f64::from_bits(1);
        assert_eq!(effective_area_bounds(g([0.;2],[tiny;2]),[-0.0,0.0]).unwrap(),[0.;2]);
        let a = g([8.;2],[f64::MAX;2]);
        let b = g([4.;2],[-f64::MAX;2]);
        assert_eq!(effective_area_difference(a,b,[-0.0,0.0]).unwrap(),[4.;2]);
    }

    #[test]
    fn finite_box_preconditions_including_unchosen_corners_are_checked() {
        let z = [0.;2];
        assert!(outward_difference([1.,0.],z).is_err());
        assert!(outward_product(z,[0.,f64::INFINITY]).is_err());
        assert!(outward_product([f64::MAX;2],[next_up(1.);2]).is_err());
        assert!(effective_area_bounds(g(z,[f64::NAN,1.]),z).is_err());
        assert!(effective_area_difference(g(z,z),g([0.,f64::INFINITY],z),z).is_err());
        assert!(effective_area_difference(g(z,z),g(z,z),[1.,-1.]).is_err());
    }
}
