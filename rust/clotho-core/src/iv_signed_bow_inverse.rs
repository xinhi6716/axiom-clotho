//! Prospective inverse of a fixed, physically qualified transfer at one future
//! knot. Three independent references came first; there is no DUT label here.
//! Scale x=s*u with -1<=u<=1. The model is a+d*u+e*(1-u*u).
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_terminal_cubic::{closed_roots, Root, Roots},
};
use std::cmp::Ordering;

type V = [Rat; 3];
type P = [Rat; 2];
type Row = (V, Rat);
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn neg(a: &Rat) -> Rat {
    n(0).sub(a)
}
fn basis(i: usize) -> V {
    [[1, -1, 0], [1, 0, 1], [1, 1, 0]][i].map(n)
}
fn dot(x: &V, y: &V) -> Rat {
    (0..3).fold(n(0), |s, j| s.add(&x[j].mul(&y[j])))
}
fn cross(x: &V, y: &V) -> V {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        x[j].mul(&y[k]).sub(&x[k].mul(&y[j]))
    })
}
fn vertices(rows: &[Row]) -> Vec<V> {
    let mut out = Vec::new();
    for i in 0..rows.len() {
        for j in 0..i {
            for k in 0..j {
                let (a, b, c) = (&rows[i], &rows[j], &rows[k]);
                let bc = cross(&b.0, &c.0);
                let det = dot(&a.0, &bc);
                if det == n(0) {
                    continue;
                }
                let ca = cross(&c.0, &a.0);
                let ab = cross(&a.0, &b.0);
                let v = std::array::from_fn(|h| {
                    bc[h]
                        .mul(&a.1)
                        .add(&ca[h].mul(&b.1))
                        .add(&ab[h].mul(&c.1))
                        .div(&det)
                });
                if !out.contains(&v) && rows.iter().all(|(h, r)| dot(h, &v) <= *r) {
                    out.push(v);
                }
            }
        }
    }
    out.sort();
    out
}
fn constraints(m: &[P; 3], bows: &P, min_d: &Rat) -> Vec<Row> {
    let mut p = Vec::new();
    for i in 0..3 {
        let a = basis(i);
        p.push((a.clone().map(|r| neg(&r)), neg(&m[i][0])));
        p.push((a, m[i][1].clone()));
    }
    p.push(([0, 0, -1].map(n), neg(&bows[0])));
    p.push(([0, 0, 1].map(n), bows[1].clone()));
    for s in [-2, 2] {
        p.push(([0, -1, s].map(n), neg(min_d)));
    }
    p
}

#[derive(Debug)]
pub struct Witness {
    /// Transfer coefficients a,d,e using the dimensionless u=x/scale.
    pub params_cf: [Exact; 3],
    /// Signed report-minus-transfer errors, ordered minus, zero, plus.
    pub standard_errors_cf: [Exact; 3],
    pub raw_report_cf: Exact,
    pub dut_error_cf: Exact,
    /// [constant, linear, quadratic] in PHYSICAL x, zero at the endpoint.
    /// There is exactly one root in the closed certified physical range.
    pub polynomial_cf: [Exact; 3],
    /// Present iff this selected root is rational, even if not dyadic.
    pub rational_x_cf: Option<Exact>,
    /// Rounded outward for convenience only; never used for selection.
    pub x_display_bracket: [Option<f64>; 2],
    pub sign: i8,
}
#[derive(Debug)]
pub enum Model {
    IncompatibleStandards,
    OutsideCommonDomain {
        common_raw_cf: Option<[Exact; 2]>,
    },
    Issued {
        nvertices: usize,
        endpoints: Box<[Witness; 2]>,
    },
}
#[derive(Debug)]
pub struct Comparison {
    pub affine: Model,
    pub bounded_even_bow: Model,
}
pub fn same_level(x: Fraction, s: Fraction, sign: i64) -> Result<bool, &'static str> {
    Ok(f(x)? == f(s)?.mul(&n(sign)))
}
fn root(v: &V, s: &Rat, y: &Rat, upper: &Rat, lower: &Rat) -> Result<(Root, V), &'static str> {
    let c = [
        v[0].add(&v[2]).sub(y),
        v[1].div(s),
        neg(&v[2]).div(&s.mul(s)),
    ];
    let coeff = std::array::from_fn(|i| c.get(i).cloned().unwrap_or_else(|| n(0)));
    match closed_roots(coeff, lower, upper)? {
        Roots::Finite(mut roots) if roots.len() == 1 => Ok((roots.pop().unwrap(), c)),
        _ => Err("internal: positive derivative must give one in-range root"),
    }
}
fn rational(c: &V) -> Option<Rat> {
    if c[2] == n(0) {
        return Some(neg(&c[0]).div(&c[1]));
    }
    let d = c[1]
        .mul(&c[1])
        .sub(&n(4).mul(&c[0]).mul(&c[2]))
        .sqrt_exact()?;
    // b > 0 and the selected root has positive derivative.
    Some(n(-2).mul(&c[0]).div(&c[1].add(&d)))
}
fn solve(p: Vec<V>, s: &Rat, reads: &V, raw: &P, dut_error: &P) -> Result<Model, &'static str> {
    if p.is_empty() {
        return Ok(Model::IncompatibleStandards);
    }
    let lower = neg(s);
    // This contract issues only if EVERY admissible calibration can invert
    // EVERY raw/error combination on the declared domain, no silent cropping.
    let y = [raw[0].sub(&dut_error[1]), raw[1].sub(&dut_error[0])];
    let a = p.iter().map(|v| v[0].sub(&v[1])).max().unwrap();
    let b = p.iter().map(|v| v[0].add(&v[1])).min().unwrap();
    if y[0] < a || y[1] > b {
        return Ok(Model::OutsideCommonDomain {
            common_raw_cf: (a <= b).then(|| [cf(&a), cf(&b)]),
        });
    }
    let mut endpoints = Vec::new();
    for side in 0..2 {
        let mut best: Option<(usize, Root, V)> = None;
        for (j, v) in p.iter().enumerate() {
            let (r, c) = root(v, s, &y[side], s, &lower)?;
            let keep = best.as_ref().map_or(true, |(_, old, _)| {
                r.cmp_root(old)
                    == if side == 0 {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
            });
            if keep {
                best = Some((j, r, c));
            }
        }
        let (id, r, c) = best.unwrap();
        let v = &p[id];
        let rr = rational(&c);
        let sign = match r.cmp_rat(&n(0)) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        };
        endpoints.push(Witness {
            params_cf: std::array::from_fn(|i| cf(&v[i])),
            standard_errors_cf: std::array::from_fn(|i| cf(&reads[i].sub(&dot(&basis(i), v)))),
            raw_report_cf: cf(&raw[side]),
            dut_error_cf: cf(&dut_error[1 - side]),
            polynomial_cf: std::array::from_fn(|i| cf(&c[i])),
            rational_x_cf: rr.as_ref().map(cf),
            x_display_bracket: rr.as_ref().map_or_else(|| r.bracket(), Rat::bracket),
            sign,
        });
    }
    Ok(Model::Issued {
        nvertices: p.len(),
        endpoints: Box::new(endpoints.try_into().expect("two endpoints")),
    })
}
/// Compare the nested affine control against the even-bow family without
/// changing any standard, signed error, derivative floor, or forecast. All
/// interval errors are jointly Cartesian hard sets (not standard deviations).
pub fn project(
    scale: Fraction,
    minimum_gain: Fraction,
    bow_band: Band,
    reported: [Fraction; 3],
    errors: [Band; 3],
    raw: Band,
    dut_error: Band,
) -> Result<Comparison, &'static str> {
    let (s, g, bows) = (f(scale)?, f(minimum_gain)?, band(bow_band)?);
    if s <= n(0) || g <= n(0) || bows[0] > n(0) || bows[1] < n(0) {
        return Err("positive scale and slope floor required; nested bow band must contain zero");
    }
    let reads = [f(reported[0])?, f(reported[1])?, f(reported[2])?];
    let errs = [band(errors[0])?, band(errors[1])?, band(errors[2])?];
    let m = std::array::from_fn(|i| [reads[i].sub(&errs[i][1]), reads[i].sub(&errs[i][0])]);
    let min_d = g.mul(&s);
    let (raw, err) = (band(raw)?, band(dut_error)?);
    let calc = |range: &P| {
        solve(
            vertices(&constraints(&m, range, &min_d)),
            &s,
            &reads,
            &raw,
            &err,
        )
    };
    Ok(Comparison {
        affine: calc(&[n(0), n(0)])?,
        bounded_even_bow: calc(&bows)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fz(i: i64) -> Fraction {
        [i, 1]
    }
    fn point(i: i64) -> Band {
        [fz(i); 2]
    }
    fn id() -> [Fraction; 3] {
        [fz(-1), fz(0), fz(1)]
    }
    fn issued(m: Model) -> Box<[Witness; 2]> {
        if let Model::Issued { endpoints, .. } = m {
            endpoints
        } else {
            panic!("{m:?}")
        }
    }
    fn q(a: i64, b: i64) -> Exact {
        cf(&f([a, b]).unwrap())
    }
    #[test]
    fn nonzero_center_excludes_affine_and_exact_signed_irrational_is_attained() {
        for s in [-1, 1] {
            let out = project(
                fz(2),
                [1, 4],
                [[-1, 2], [1, 2]],
                [fz(-1), [s, 4], fz(1)],
                [point(0); 3],
                point(0),
                point(0),
            )
            .unwrap();
            assert!(matches!(out.affine, Model::IncompatibleStandards));
            let w = issued(out.bounded_even_bow);
            assert_eq!(w[0].sign, (-s) as i8);
            assert_eq!(w[0].rational_x_cf, None);
            assert_eq!(w[0].polynomial_cf, [q(s, 4), q(1, 2), q(-s, 16)]);
            assert_eq!(w[0].params_cf, [q(0, 1), q(1, 1), q(s, 4)]);
            assert_eq!(w[0].standard_errors_cf, [q(0, 1), q(0, 1), q(0, 1)]);
            assert_eq!(w[0].x_display_bracket, w[1].x_display_bracket);
            let [lo, hi] = w[0].x_display_bracket;
            assert!(lo.unwrap() < hi.unwrap());
        }
    }
    #[test]
    fn rational_offcenter_with_signed_asymmetric_dut_error() {
        let mut reads = id();
        reads[1] = [1, 4];
        let out = project(
            fz(1),
            [1, 2],
            [[-1, 4], [1, 4]],
            reads,
            [point(0); 3],
            [[11, 16], [11, 16]],
            [[0, 1], [1, 2]],
        )
        .unwrap();
        let w = issued(out.bounded_even_bow);
        // y=11/16 gives x=1/2; y=3/16 gives the negative interior root.
        assert_eq!(w[1].rational_x_cf, Some(q(1, 2)));
        assert_eq!(w[0].sign, -1);
        assert_eq!(w[0].dut_error_cf, q(1, 2));
        assert_eq!(w[1].dut_error_cf, q(0, 1));
    }
    #[test]
    fn uncertain_center_through_zero_and_strict_common_domain() {
        let mut e = [point(0); 3];
        e[1] = [[-1, 4], [1, 4]];
        let out = project(fz(1), [1, 2], e[1], id(), e, point(0), point(0)).unwrap();
        assert_eq!(issued(out.affine)[0].rational_x_cf, Some(q(0, 1)));
        let w = issued(out.bounded_even_bow);
        assert_eq!((w[0].sign, w[1].sign), (-1, 1));
        assert_eq!(
            (
                w[0].standard_errors_cf[1].clone(),
                w[1].standard_errors_cf[1].clone()
            ),
            (q(-1, 4), q(1, 4))
        );
        for i in [0usize, 2] {
            e[i] = [[-1, 2], [1, 2]];
        }
        let p = project(fz(1), [1, 4], e[1], id(), e, [[-1, 1], [1, 1]], point(0)).unwrap();
        assert!(matches!(
            p.bounded_even_bow,
            Model::OutsideCommonDomain { .. }
        ));
    }
    #[test]
    fn signed_lagrange_corner_oracle_on_both_sides() {
        // Free standard response cube (all 8 corners satisfy loose common priors).
        // On (0,1), Lagrange weights are (-,+,+); on (-1,0) they are (+,+,-).
        // This independently picks the exact signed standard errors at both extrema,
        // without enumerating coefficient-plane intersections or comparing roots.
        let e = [[-1, 8], [1, 8]];
        for y in [-1, 1] {
            let raw = [[y, 2]; 2];
            let p = project(
                fz(1),
                [1, 4],
                [[-1, 2], [1, 2]],
                id(),
                [e; 3],
                raw,
                point(0),
            )
            .unwrap();
            let w = match p.bounded_even_bow {
                Model::Issued {
                    nvertices,
                    endpoints,
                } => {
                    assert_eq!(nvertices, 8);
                    endpoints
                }
                _ => panic!("expected fully qualified cube"),
            };
            let signs = if y > 0 { [1, -1, -1] } else { [-1, -1, 1] };
            for i in 0..2 {
                assert_eq!(w[i].sign, y as i8);
                assert_eq!(
                    w[i].standard_errors_cf,
                    signs.map(|k| q(if i == 0 { k } else { -k }, 8))
                );
            }
        }
    }
    #[test]
    fn three_nodes_alone_cannot_qualify_the_transfer_family() {
        // Strictly monotone odd cubic h=u+u*(1-u²)/4, derivative >=1/2.
        // It shares all three affine standards, but not the half-scale DUT.
        let cubic = |x: &Rat| x.add(&x.mul(&n(1).sub(&x.mul(x))).div(&n(4)));
        for u in [-1, 0, 1] {
            assert_eq!(cubic(&n(u)), n(u));
        }
        let half = f([1, 2]).unwrap();
        assert_eq!(cubic(&half), f([19, 32]).unwrap());
        let o = project(
            fz(1),
            [1, 2],
            [[-1, 4], [1, 4]],
            id(),
            [point(0); 3],
            [[19, 32]; 2],
            point(0),
        )
        .unwrap();
        assert_eq!(issued(o.bounded_even_bow)[0].rational_x_cf, Some(q(19, 32)));
        assert_ne!(q(19, 32), q(1, 2));
    }
    #[test]
    fn gain_floor_closed_boundary_and_malformed_inputs() {
        let r = [fz(-1), [1, 4], fz(1)];
        assert!(matches!(
            project(
                fz(1),
                [5001, 10000],
                [[-1, 4], [1, 4]],
                r,
                [point(0); 3],
                point(0),
                point(0)
            )
            .unwrap()
            .bounded_even_bow,
            Model::IncompatibleStandards
        ));
        assert!(project(fz(1), fz(0), point(0), r, [point(0); 3], point(0), point(0)).is_err());
        assert!(project(fz(1), fz(1), point(1), r, [point(0); 3], point(0), point(0)).is_err());
        assert!(project(
            fz(1),
            fz(1),
            point(0),
            r,
            [point(0); 3],
            [[1, 1], [-1, 1]],
            point(0)
        )
        .is_err());
    }
}
