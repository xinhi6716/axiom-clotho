//! Sharp worst remaining uncertainty after *all* declared finite reads of one
//! pinned trajectory are fused. This is an ex-ante, distribution-free width:
//! the common reports returned below are attaining examples, not observations.
//!
//! Let each world's increments satisfy |d_i| <= c_i and sum d_i = delta.
//! Write the two worlds as m-g and m+g. Their feasible half-differences have
//! sum g=0, |g_i|<=c_i, and sum |g_i| <= sum c_i - |delta|. In fact the
//! midpoint increments may use any value within +/-(c_i-|g_i|), whose
//! capacities suffice to produce exactly delta. For independent additive
//! report error [l_j,u_j], the two worlds can share the jth observed number
//! precisely when |B_j g| <= (u_j-l_j)/2. Hence the sharp diameter is
//! 2 max a.g subject to these constraints, not min_j width(j).
//!
//! Operators are affine in the *actual finite path increments*. For example,
//! on a registered knot grid an atomic read of z(t_k) has ones on increments
//! before that knot and zeros later. Signed weighted sums use the corresponding
//! weighted coefficients. A continuous boxcar is NOT an atomic mean in this
//! model. Bound qualification, fixed endpoint information, common coordinates,
//! and the joint Cartesian hard-error model must be established independently.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;

pub type Exact = (bool, Vec<String>);

fn zero() -> Rat {
    Rat::from_i64(0)
}
fn one() -> Rat {
    Rat::from_i64(1)
}
fn neg(x: &Rat) -> Rat {
    zero().sub(x)
}
fn abs(x: &Rat) -> Rat {
    if x.sign() == Ordering::Less {
        neg(x)
    } else {
        x.clone()
    }
}
fn total(xs: &[Rat]) -> Rat {
    xs.iter().fold(zero(), |s, x| s.add(x))
}
fn dot(xs: &[Rat], ys: &[Rat]) -> Rat {
    xs.iter()
        .zip(ys)
        .filter(|(x, y)| x.sign() != Ordering::Equal && y.sign() != Ordering::Equal)
        .fold(zero(), |v, (x, y)| v.add(&x.mul(y)))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FusionWidth(pub(crate) Rat);
impl FusionWidth {
    pub fn cf(&self) -> Exact {
        cf(&self.0)
    }
}

#[derive(Clone, Debug)]
pub struct FiniteReferenceRow {
    /// One coefficient for each registered increment, in acquisition order.
    pub coefficients: Vec<f64>,
    pub raw_offset: f64,
    /// Inclusive additive report error [lower, upper], not an error variance.
    pub error: [f64; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct LpPoint {
    pub(crate) value: Rat,
    pub(crate) variables: Vec<Rat>,
}

/// Exact primal dictionary for max c*x, A*x <= b, x>=0; requires b>=0.
/// Slack basis starts feasible even with duplicate/dependent equalities.
/// Bland's index rule handles zero-ratio ties without an epsilon. Certify the
/// returned optimum against the *original* rows via a feasible dual with
/// identical cost. A deterministic size/pivot limit returns no claimed bound.
pub(crate) fn max_from_origin(
    a: &[Vec<Rat>],
    b: &[Rat],
    c: &[Rat],
) -> Result<Option<LpPoint>, String> {
    let n = c.len();
    let m = b.len();
    if a.len() != m
        || a.iter().any(|r| r.len() != n)
        || b.iter().any(|v| v.sign() == Ordering::Less)
    {
        return Err("exact LP needs matching rows and a feasible origin".into());
    }
    if n > 64 || m > 384 {
        return Ok(None);
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();
    let mut gain = c.to_vec();
    let mut nonbasic: Vec<_> = (0..n).collect();
    let mut basic: Vec<_> = (n..n + m).collect();
    let mut iterations = 0usize;
    loop {
        let entering = (0..n)
            .filter(|&j| gain[j].sign() == Ordering::Greater)
            .min_by_key(|&j| nonbasic[j]);
        let Some(j)=entering else {break;};
        if iterations >= 2048 {
            return Ok(None);
        }
        iterations += 1;
        let mut best: Option<(usize, Rat)> = None;
        for i in 0..m {
            if mat[i][j].sign() != Ordering::Greater {
                continue;
            }
            let ratio = rhs[i].div(&mat[i][j]);
            if best.as_ref().map_or(true, |(k, v)| {
                ratio < *v || (ratio == *v && basic[i] < basic[*k])
            }) {
                best = Some((i, ratio));
            }
        }
        let (s, rb) = best.ok_or("unbounded exact LP objective")?;
        let pivot = mat[s][j].clone();
        let mut row = mat[s].clone();
        for (k, x) in row.iter_mut().enumerate() {
            if k == j {
                *x = one().div(&pivot);
            } else if x.sign() != Ordering::Equal {
                *x = x.div(&pivot);
            }
        }
        // Substitute the new basic variable into all other rows, using the
        // leaving slack/structural variable as this column's new nonbasic ID.
        for i in 0..m {
            if i == s {
                continue;
            }
            let f = mat[i][j].clone();
            if f.sign() == Ordering::Equal {
                continue;
            }
            if rb.sign() != Ordering::Equal {
                rhs[i] = rhs[i].sub(&f.mul(&rb));
            }
            for (k, x) in row.iter().enumerate() {
                if x.sign() == Ordering::Equal {
                    continue;
                }
                if k == j {
                    mat[i][k] = neg(&f.mul(x));
                } else {
                    mat[i][k] = mat[i][k].sub(&f.mul(x));
                }
            }
        }
        let f = gain[j].clone();
        for (k, x) in row.iter().enumerate() {
            if x.sign() == Ordering::Equal {
                continue;
            }
            if k == j {
                gain[k] = neg(&f.mul(x));
            } else {
                gain[k] = gain[k].sub(&f.mul(x));
            }
        }
        mat[s] = row;
        rhs[s] = rb;
        std::mem::swap(&mut basic[s], &mut nonbasic[j]);
    }
    let mut primal = vec![zero(); n];
    let mut dual = vec![zero(); m];
    for (i, &v) in basic.iter().enumerate() {
        if v < n {
            primal[v] = rhs[i].clone();
        }
    }
    for (j, &v) in nonbasic.iter().enumerate() {
        if v >= n {
            dual[v - n] = neg(&gain[j]);
        }
    }
    let value = dot(c, &primal);
    // Recompute inequalities and weak-duality equality outside the dictionary.
    if primal
        .iter()
        .chain(&dual)
        .any(|x| x.sign() == Ordering::Less)
        || a.iter()
            .zip(b)
            .any(|(row, bound)| dot(row, &primal) > *bound)
        || (0..n).any(|j| {
            let lhs = a
                .iter()
                .zip(&dual)
                .filter(|(r, y)| r[j].sign() != Ordering::Equal && y.sign() != Ordering::Equal)
                .fold(zero(), |s, (r, y)| s.add(&r[j].mul(y)));
            lhs < c[j]
        })
        || dot(b, &dual) != value
    {
        return Err("exact LP primal/dual replay failed".into());
    }
    Ok(Some(LpPoint {
        value,
        variables: primal,
    }))
}

#[derive(Clone, Debug)]
pub(crate) struct FusionPair {
    pub(crate) width: Rat,
    /// Original low/high target paths, as actual increments on the same grid.
    pub(crate) increments: [Vec<Rat>; 2],
}

fn split_row(xs: &[Rat]) -> Vec<Rat> {
    xs.iter().cloned().chain(xs.iter().map(neg)).collect()
}

/// Rows are (linear functional on increments, half-width allowed for its
/// half-difference). Used also by models that derive such strips from joint
/// errors rather than assuming independent reports.
pub(crate) fn solve_fusion_exact(
    caps: &[Rat],
    delta: &Rat,
    target: &[Rat],
    rows: &[(Vec<Rat>, Rat)],
) -> Result<Option<FusionPair>, String> {
    let n = caps.len();
    if n == 0
        || n != target.len()
        || caps.iter().any(|v| v.sign() == Ordering::Less)
        || rows
            .iter()
            .any(|(r, w)| r.len() != n || w.sign() == Ordering::Less)
    {
        return Err("malformed finite path or error strip".into());
    }
    if n > 16 || rows.len() > 152 {
        return Ok(None);
    }
    let k = total(caps).sub(&abs(delta));
    if k.sign() == Ordering::Less {
        return Err("endpoint outside total increment capacity".into());
    }
    // g=p-q, p,q>=0. The actual |g| can only be smaller than p+q;
    // conversely every feasible g uses its true positive/negative parts.
    let mut a = Vec::with_capacity(n + 3 + 2 * rows.len());
    let mut b = Vec::with_capacity(a.capacity());
    for (i, cap) in caps.iter().enumerate() {
        let mut row = vec![zero(); 2 * n];
        row[i] = one();
        row[n + i] = one();
        a.push(row);
        b.push(cap.clone());
    }
    a.push(vec![one(); 2 * n]);
    b.push(k);
    let mut strip = |r: &[Rat], w: &Rat| {
        let row = split_row(r);
        a.push(row.iter().map(neg).collect());
        b.push(w.clone());
        a.push(row);
        b.push(w.clone());
    };
    strip(&vec![one(); n], &zero()); // both directions of pinned sum g = 0
    for (r, w) in rows {
        strip(r, w);
    }
    let Some(solution)=max_from_origin(&a,&b,&split_row(target))? else {return Ok(None);};
    let g: Vec<_> = (0..n)
        .map(|i| solution.variables[i].sub(&solution.variables[n + i]))
        .collect();
    let spare: Vec<_> = caps.iter().zip(&g).map(|(c, v)| c.sub(&abs(v))).collect();
    let sum_spare = total(&spare);
    let mids: Vec<_> = spare
        .iter()
        .map(|s| {
            if sum_spare.sign() == Ordering::Equal {
                zero()
            } else {
                s.mul(delta).div(&sum_spare)
            }
        })
        .collect();
    let increments: [Vec<Rat>; 2] = std::array::from_fn(|side| {
        mids.iter()
            .zip(&g)
            .map(|(m, x)| if side == 0 { m.sub(x) } else { m.add(x) })
            .collect()
    });
    let width = solution.value.add(&solution.value);
    if increments
        .iter()
        .any(|d| total(d) != *delta || d.iter().zip(caps).any(|(v, c)| abs(v) > *c))
        || dot(target, &increments[1]).sub(&dot(target, &increments[0])) != width
        || rows.iter().any(|(r, w)| abs(&dot(r, &g)) > *w)
    {
        return Err("attaining joint finite paths failed replay".into());
    }
    Ok(Some(FusionPair { width, increments }))
}

#[derive(Clone, Debug)]
struct FusionResult {
    pair: FusionPair,
    targets: [Rat; 2],
    common: Vec<Rat>,
    errors: [Vec<Rat>; 2],
}
#[derive(Clone, Debug)]
pub struct FiniteFusion {
    status: &'static str,
    issued: Option<FusionResult>,
}
impl FiniteFusion {
    pub fn status(&self) -> &'static str {
        self.status
    }
    pub fn worst_width(&self) -> Option<FusionWidth> {
        self.issued
            .as_ref()
            .map(|r| FusionWidth(r.pair.width.clone()))
    }
    pub fn worst_width_cf(&self) -> Option<Exact> {
        self.issued.as_ref().map(|r| cf(&r.pair.width))
    }
    pub fn target_values_cf(&self) -> Option<[Exact; 2]> {
        self.issued
            .as_ref()
            .map(|r| std::array::from_fn(|i| cf(&r.targets[i])))
    }
    pub fn increments_cf(&self) -> Option<[Vec<Exact>; 2]> {
        self.issued
            .as_ref()
            .map(|r| std::array::from_fn(|i| r.pair.increments[i].iter().map(cf).collect()))
    }
    /// Full lower/upper paths at consecutive knots, relative to the first knot.
    pub fn relative_paths_cf(&self) -> Option<[Vec<Exact>; 2]> {
        self.issued.as_ref().map(|r| {
            std::array::from_fn(|i| {
                let mut h = zero();
                let mut path = vec![cf(&h)];
                for d in &r.pair.increments[i] {
                    h = h.add(d);
                    path.push(cf(&h));
                }
                path
            })
        })
    }
    pub fn common_reports_cf(&self) -> Option<Vec<Exact>> {
        self.issued
            .as_ref()
            .map(|r| r.common.iter().map(cf).collect())
    }
    pub fn errors_cf(&self) -> Option<[Vec<Exact>; 2]> {
        self.issued
            .as_ref()
            .map(|r| std::array::from_fn(|i| r.errors[i].iter().map(cf).collect()))
    }
}
fn hold(status: &'static str) -> FiniteFusion {
    FiniteFusion {
        status,
        issued: None,
    }
}

/// Exact for the supplied finite binary64 values (no decimal tolerance).
/// The target and raw reports are affine in the same original increments.
/// Zero reports means the full prior. Each returned lower/upper path really
/// generates *the same vector* of reports using allowed signed errors. They
/// need not be unconditional extrema of the target.
///
pub fn fuse_finite_references(
    caps: &[f64],
    end_change: f64,
    target: &[f64],
    target_offset: f64,
    rows: &[FiniteReferenceRow],
    independently_qualified: bool,
) -> Result<FiniteFusion, String> {
    let n = caps.len();
    if n == 0
        || n != target.len()
        || !end_change.is_finite()
        || !target_offset.is_finite()
        || caps.iter().any(|x| !x.is_finite() || *x < 0.)
        || target.iter().any(|x| !x.is_finite())
        || rows.iter().any(|r| {
            r.coefficients.len() != n
                || r.coefficients.iter().any(|x| !x.is_finite())
                || !r.raw_offset.is_finite()
                || !r.error.iter().all(|v| v.is_finite())
                || r.error[0] > r.error[1]
        })
    {
        return Err(
            "finite matched increment coefficients, nonnegative caps and ordered errors required"
                .into(),
        );
    }
    if !independently_qualified {
        return Ok(hold("unqualified_finite_reference_fusion"));
    }
    if n > 16 || rows.len() > 16 {
        return Ok(hold("exact_fusion_work_limit"));
    }
    let cv = |xs: &[f64]| xs.iter().map(|&x| Rat::from_f64(x)).collect::<Vec<_>>();
    let (caps, target, delta) = (cv(caps), cv(target), Rat::from_f64(end_change));
    if abs(&delta) > total(&caps) {
        return Ok(hold("incompatible_pinned_endpoints"));
    }
    let strips: Vec<_> = rows
        .iter()
        .map(|r| {
            (
                cv(&r.coefficients),
                Rat::from_f64(r.error[1])
                    .sub(&Rat::from_f64(r.error[0]))
                    .div(&Rat::from_i64(2)),
            )
        })
        .collect();
    let Some(pair)=solve_fusion_exact(&caps,&delta,&target,&strips)? else {return Ok(hold("exact_fusion_work_limit"));};
    let targets = std::array::from_fn(|i| {
        Rat::from_f64(target_offset).add(&dot(&target, &pair.increments[i]))
    });
    let mut common = vec![];
    let mut errors: [Vec<Rat>; 2] = std::array::from_fn(|_| Vec::with_capacity(rows.len()));
    for (row, (b, _)) in rows.iter().zip(&strips) {
        let lo = Rat::from_f64(row.error[0]);
        let hi = Rat::from_f64(row.error[1]);
        let raw: [Rat; 2] = std::array::from_fn(|i| {
            Rat::from_f64(row.raw_offset).add(&dot(b, &pair.increments[i]))
        });
        let report = raw[0].clone().max(raw[1].clone()).add(&lo);
        for i in 0..2 {
            let e = report.sub(&raw[i]);
            if e < lo || e > hi {
                return Err("common finite report failed hard error replay".into());
            }
            errors[i].push(e);
        }
        common.push(report);
    }
    Ok(FiniteFusion {
        status: "issued",
        issued: Some(FusionResult {
            pair,
            targets,
            common,
            errors,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(x: f64) -> Rat {
        Rat::from_f64(x)
    }
    fn vs(xs: &[f64]) -> Vec<Rat> {
        xs.iter().map(|&x| q(x)).collect()
    }
    fn row(co: &[f64], offset: f64, l: f64, u: f64) -> FiniteReferenceRow {
        FiniteReferenceRow {
            coefficients: co.to_vec(),
            raw_offset: offset,
            error: [l, u],
        }
    }
    fn replay(
        caps: &[f64],
        delta: f64,
        t: &[f64],
        off: f64,
        rows: &[FiniteReferenceRow],
    ) -> FusionResult {
        let p = fuse_finite_references(caps, delta, t, off, rows, true).unwrap();
        assert_eq!(p.status(), "issued");
        let r = p.issued.unwrap();
        for i in 0..2 {
            let d = &r.pair.increments[i];
            assert_eq!(total(d), q(delta));
            assert!(d.iter().zip(caps).all(|(v, &c)| abs(v) <= q(c)));
            assert_eq!(dot(&vs(t), d).add(&q(off)), r.targets[i]);
            for (j, row) in rows.iter().enumerate() {
                let e = &r.errors[i][j];
                assert!(e >= &q(row.error[0]) && e <= &q(row.error[1]));
                assert_eq!(
                    dot(&vs(&row.coefficients), d)
                        .add(&q(row.raw_offset))
                        .add(e),
                    r.common[j]
                );
            }
        }
        assert_eq!(r.targets[1].sub(&r.targets[0]), r.pair.width);
        r
    }
    #[test]
    fn two_finite_reads_reveal_a_knot_neither_individual_read_recovers() {
        // Pins z(0)=z(10)=0, unit Lipschitz. Target z(4). A=z(1),
        // B=(z(1)+z(3))/2; with both, z(3)=2B-A exactly.
        let caps = [1., 2., 1., 6.];
        let t = [1., 1., 1., 0.];
        let a = row(&[1., 0., 0., 0.], 0., 0., 0.);
        let b = row(&[1., 0.5, 0., 0.], 0., 0., 0.);
        for (reads, expected) in [
            (vec![], 8.),
            (vec![a.clone()], 6.),
            (vec![b.clone()], 4.),
            (vec![a.clone(), b.clone()], 2.),
            (vec![b, a.clone(), a], 2.),
        ] {
            assert_eq!(replay(&caps, 0., &t, 0., &reads).pair.width, q(expected));
        }
    }

    #[test]
    fn pins_consume_shared_slack_and_saturated_or_single_cell_is_unique() {
        let t = [1., 0.];
        for delta in [-1.5, 1.5] {
            let out = replay(&[1., 1.], delta, &t, 0., &[]);
            assert_eq!(out.pair.width, q(0.5));
        }
        for delta in [-2., 2.] {
            let out = replay(&[1., 0., 1.], delta, &[7., -10., 3.], 1., &[]);
            assert_eq!(out.pair.width, zero());
            assert_eq!(out.pair.increments[0], out.pair.increments[1]);
        }
        assert_eq!(replay(&[3.], -1., &[2.], 1., &[]).pair.width, zero());
        assert_eq!(replay(&[0.], 0., &[-2.], -1., &[]).pair.width, zero());
    }

    #[test]
    fn asymmetric_displaced_errors_and_non_dyadic_width_share_original_reports() {
        let co = [3., 0.];
        let positive = vec![row(&co, -17., 1.25, 2.25), row(&[0., 0.], 7., -8., -8.)];
        let negative = vec![row(&co, 0., -3., -2.), row(&[0., 0.], 0., 0., 0.)];
        let a = replay(&[2., 3.], 0.5, &[1., 0.], 13., &positive);
        let b = replay(&[2., 3.], 0.5, &[1., 0.], 0., &negative);
        assert_eq!(a.pair.width, one().div(&q(3.)));
        assert_eq!(a.pair.width, b.pair.width);
        assert_eq!(a.common[1], q(-1.));
        assert_eq!(a.common[0].sub(&b.common[0]), q(-12.75));
    }

    #[test]
    fn error_halfwidth_below_binary64_subnormal_is_not_collapsed() {
        let tiny = f64::from_bits(1);
        let a = replay(
            &[1., 1.],
            0.,
            &[1., 0.],
            0.,
            &[row(&[1., 0.], 0., 0., tiny)],
        );
        assert_eq!(a.pair.width, q(tiny));
    }

    #[test]
    fn two_cell_sweep_agrees_with_independent_original_scalar_bounds() {
        // Eliminate d1=delta-d0 in the *original* paths. Their d0 values
        // must both lie in [max(-c0,delta-c1),min(c0,delta+c1)]. Every
        // report j then limits their separation by (u-l)/|B0-B1|, or
        // imposes no restriction for a constant report. No LP in this oracle.
        let mut count = 0;
        for c0 in [0., 1., 2.] {
            for c1 in [0.5, 1.5] {
                for delta in [-1.5, 0., 0.5, 1.5] {
                    let low = neg(&q(c0)).max(q(delta).sub(&q(c1)));
                    let hi = q(c0).min(q(delta).add(&q(c1)));
                    if hi < low {
                        continue;
                    }
                    for sign in [-1., 1.] {
                        for h in [0., 0.25, 1.] {
                            let rows = [
                                row(&[2. * sign, -sign], 1., 2., 2. + h),
                                row(&[1., 1.], -2., 0., 0.),
                                row(&[0.5, -0.75], 0., -1., 0.25),
                            ];
                            let mut free = hi.sub(&low);
                            for r in &rows {
                                let slope = abs(&q(r.coefficients[0]).sub(&q(r.coefficients[1])));
                                if slope > zero() {
                                    free = free.min(q(r.error[1]).sub(&q(r.error[0])).div(&slope));
                                }
                            }
                            let t = [sign, 2.5];
                            let expected = free.mul(&abs(&q(t[0]).sub(&q(t[1]))));
                            let d = replay(&[c0, c1], delta, &t, 7., &rows);
                            assert_eq!(d.pair.width, expected);
                            count += 1;
                        }
                    }
                }
            }
        }
        assert!(count >= 100);
    }

    #[test]
    fn degenerate_cycling_example_has_exact_dual_certified_optimum() {
        let a = [
            vs(&[0.5, -5.5, -2.5, 9.]),
            vs(&[0.5, -1.5, -0.5, 1.]),
            vs(&[1., 0., 0., 0.]),
        ];
        let s = max_from_origin(&a, &vs(&[0., 0., 1.]), &vs(&[10., -57., -9., -24.]))
            .unwrap()
            .unwrap();
        assert_eq!(s.value, one());
        assert_eq!(s.variables, vs(&[1., 0., 1., 0.]));
        assert!(max_from_origin(&[], &[], &[one()]).is_err());
        assert!(max_from_origin(&[vec![one()]], &[neg(&one())], &[one()]).is_err());
    }

    #[test]
    fn malformed_is_not_hold_and_hold_never_has_an_attained_width() {
        let ok = [1., 1.];
        let t = [1., 0.];
        let bad = [row(&[1.], 0., 2., 2.)];
        assert!(fuse_finite_references(&ok, 0., &t, 0., &bad, false).is_err());
        assert!(fuse_finite_references(&[-1., 1.], 0., &t, 0., &[], true).is_err());
        assert!(fuse_finite_references(&ok, f64::NAN, &t, 0., &[], true).is_err());
        assert!(fuse_finite_references(&ok, 0., &t, 0., &[row(&t, 0., 1., -1.)], false).is_err());
        let p = fuse_finite_references(&ok, 0., &t, 0., &[], false).unwrap();
        assert_eq!(p.status(), "unqualified_finite_reference_fusion");
        assert!(p.increments_cf().is_none());
        assert_eq!(
            fuse_finite_references(&ok, 3., &t, 0., &[], true)
                .unwrap()
                .status(),
            "incompatible_pinned_endpoints"
        );
        let p = fuse_finite_references(&[1.; 17], 0., &[0.; 17], 0., &[], true).unwrap();
        assert_eq!(p.status(), "exact_fusion_work_limit");
        assert!(p.worst_width().is_none());
        let p =
            fuse_finite_references(&ok, 0., &t, 0., &vec![row(&t, 0., 0., 0.); 17], true).unwrap();
        assert_eq!(p.status(), "exact_fusion_work_limit");
        assert!(p.common_reports_cf().is_none());
    }
}
