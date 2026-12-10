//! One comparator bit, then one selected buffered read. No physical backdating.
use crate::{
    iv_finite_reference_fusion::{
        fuse_finite_references, max_from_origin, FiniteReferenceRow, FusionWidth,
    },
    iv_forest_rational::Rat,
    iv_square_joint_exact_triplet::cf,
};
type Exact = (bool, Vec<String>);
pub struct AdaptiveBranch {
    pub side: &'static str,
    pub selected_operator: usize,
    pub worst_width_cf: Exact,
    pub paths_cf: [Vec<Exact>; 2],
    pub scout_reports_cf: [Exact; 2],
    pub common_report_cf: Exact,
}
pub struct AdaptiveBufferedPlan {
    pub status: &'static str,
    pub prior_width_cf: Option<Exact>,
    pub adaptive_width_cf: Option<Exact>,
    pub fixed_best_width_cf: Option<Exact>,
    pub fixed_best_pairs: Vec<[usize; 2]>,
    pub strict_gain_over_fixed: Option<bool>,
    pub branches: Vec<AdaptiveBranch>,
}
impl AdaptiveBufferedPlan {
    fn empty(status: &'static str) -> Self {
        Self {
            status,
            prior_width_cf: None,
            adaptive_width_cf: None,
            fixed_best_width_cf: None,
            fixed_best_pairs: vec![],
            strict_gain_over_fixed: None,
            branches: vec![],
        }
    }
}
fn z() -> Rat {
    Rat::from_i64(0)
}
fn neg(x: &Rat) -> Rat {
    z().sub(x)
}
fn dot(a: &[Rat], b: &[Rat]) -> Rat {
    a.iter()
        .zip(b)
        .filter(|(x, y)| **x != z() && **y != z())
        .fold(z(), |s, (x, y)| s.add(&x.mul(y)))
}
fn r(x: &[f64]) -> Vec<Rat> {
    x.iter().map(|x| Rat::from_f64(*x)).collect()
}
enum Opt {
    Limited,
    Empty,
    Attained(Vec<Rat>, Rat),
}
// Feasible-origin lift: one artificial variable proves feasibility. A second
// LP translates around the proved feasible point and keeps the original caps.
fn bounded_max(a: &[Vec<Rat>], b: &[Rat], caps: &[Rat], objective: &[Rat]) -> Result<Opt, String> {
    let n = caps.len();
    let one = Rat::from_i64(1);
    let t = b.iter().fold(z(), |m, x| m.max(neg(x)));
    let mut anchor = vec![z(); n];
    if t != z() {
        let mut a0 = a
            .iter()
            .map(|row| row.iter().cloned().chain([one.clone()]).collect())
            .collect::<Vec<Vec<_>>>();
        let mut b0 = b.iter().map(|x| x.add(&t)).collect::<Vec<_>>();
        for (i, c) in caps.iter().chain([&t]).enumerate() {
            let mut row = vec![z(); n + 1];
            row[i] = one.clone();
            a0.push(row);
            b0.push(c.clone());
        }
        let mut cost = vec![z(); n + 1];
        cost[n] = one.clone();
        let Some(p)=max_from_origin(&a0,&b0,&cost)? else{return Ok(Opt::Limited);};
        if p.value < t {
            return Ok(Opt::Empty);
        }
        anchor = p.variables[..n].to_vec();
    }
    let split = |row: &[Rat]| {
        row.iter()
            .cloned()
            .chain(row.iter().map(neg))
            .collect::<Vec<_>>()
    };
    let mut a1 = a.iter().map(|x| split(x)).collect::<Vec<_>>();
    let mut b1 = b
        .iter()
        .zip(a)
        .map(|(v, row)| v.sub(&dot(row, &anchor)))
        .collect::<Vec<_>>();
    for i in 0..2 * n {
        let mut row = vec![z(); 2 * n];
        row[i] = one.clone();
        a1.push(row);
        b1.push(if i < n {
            caps[i].sub(&anchor[i])
        } else {
            anchor[i - n].clone()
        });
    }
    let Some(p)=max_from_origin(&a1,&b1,&split(objective))? else{return Ok(Opt::Limited);};
    let x = (0..n)
        .map(|i| anchor[i].add(&p.variables[i]).sub(&p.variables[i + n]))
        .collect::<Vec<_>>();
    let v = dot(objective, &x);
    if x.iter().zip(caps).any(|(x, c)| x < &z() || x > c)
        || a.iter().zip(b).any(|(a, b)| dot(a, &x) > *b)
        || v != dot(objective, &anchor).add(&p.value)
    {
        return Err("Adaptive path optimum failed replay".into());
    }
    Ok(Opt::Attained(x, v))
}
struct Witness {
    width: Rat,
    paths: [Vec<Rat>; 2],
    scouts: [Rat; 2],
    common: Rat,
}
enum Branch {
    Empty,
    Limited,
    Valid(Witness),
}
fn conditional(
    c: &[Rat],
    delta: &Rat,
    tgt: &[Rat],
    scout: &FiniteReferenceRow,
    cut: &Rat,
    below: bool,
    last: &FiniteReferenceRow,
) -> Result<Branch, String> {
    let n = c.len();
    let mut a = Vec::new();
    let mut b = Vec::new();
    let caps = c.iter().chain(c).map(|x| x.add(x)).collect::<Vec<_>>();
    let total = c.iter().fold(z(), |a, b| a.add(b));
    let h = r(&scout.coefficients);
    let off = Rat::from_f64(scout.raw_offset);
    let [e0, e1] = scout.error.map(Rat::from_f64);
    let bound = cut
        .sub(&off)
        .sub(if below { &e0 } else { &e1 })
        .add(&dot(&h, c));
    let zeros = vec![z(); n];
    let block = |i: usize, v: &[Rat]| {
        if i == 0 {
            v.iter().chain(&zeros).cloned().collect::<Vec<_>>()
        } else {
            zeros.iter().chain(v).cloned().collect::<Vec<_>>()
        }
    };
    let pin = delta.add(&total);
    let ones = vec![Rat::from_i64(1); n];
    for i in 0..2 {
        let row = block(i, &ones);
        a.push(row.clone());
        b.push(pin.clone());
        a.push(row.iter().map(neg).collect());
        b.push(neg(&pin));
        let row = block(i, &h);
        if below {
            a.push(row);
            b.push(bound.clone());
        } else {
            a.push(row.iter().map(neg).collect());
            b.push(neg(&bound));
        }
    }
    // A shared second reading exists iff its independent hard error bands
    // overlap across the two worlds. The scout reports share a bit, not a value.
    let w = r(&last.coefficients);
    let [u0, u1] = last.error.map(Rat::from_f64);
    let span = u1.sub(&u0);
    let strip = w
        .iter()
        .map(neg)
        .chain(w.iter().cloned())
        .collect::<Vec<_>>();
    a.push(strip.clone());
    b.push(span.clone());
    a.push(strip.iter().map(neg).collect());
    b.push(span);
    let obj = tgt
        .iter()
        .map(neg)
        .chain(tgt.iter().cloned())
        .collect::<Vec<_>>();
    let (x, width) = match bounded_max(&a, &b, &caps, &obj)? {
        Opt::Limited => return Ok(Branch::Limited),
        Opt::Empty => return Ok(Branch::Empty),
        Opt::Attained(x, v) => (x, v),
    };
    let paths: [Vec<Rat>; 2] =
        std::array::from_fn(|side| (0..n).map(|i| x[side * n + i].sub(&c[i])).collect());
    let scouts = std::array::from_fn(|i| {
        off.add(&dot(&h, &paths[i]))
            .add(if below { &e0 } else { &e1 })
    });
    let off = Rat::from_f64(last.raw_offset);
    let values: [Rat; 2] = std::array::from_fn(|i| off.add(&dot(&w, &paths[i])));
    let common = values[0].clone().max(values[1].clone()).add(&u0);
    if scouts
        .iter()
        .any(|v| (below && v > cut) || (!below && v < cut))
        || values
            .iter()
            .any(|v| common.sub(v) < u0 || common.sub(v) > u1)
        || dot(tgt, &paths[1]).sub(&dot(tgt, &paths[0])) != width
    {
        return Err("Adaptive two-world report replay failed".into());
    }
    Ok(Branch::Valid(Witness {
        width,
        paths,
        scouts,
        common,
    }))
}
/// Rows 0/1/2 are scout and two second alternatives. Boundary ties allow
/// either side. The fixed comparator can see both FULL analog reports for
/// any pair from the same three operators, at the same two-read cost.
pub fn plan_adaptive_buffered(
    caps: &[f64],
    delta: f64,
    target: &[f64],
    target_offset: f64,
    rows: &[FiniteReferenceRow; 3],
    threshold: f64,
    buffered_available_no_peek: bool,
    independent_cartesian_errors: bool,
) -> Result<AdaptiveBufferedPlan, String> {
    if !threshold.is_finite() || caps.len() > 12 {
        return Err("Expected finite cut and <=12 increments".into());
    }
    let _ = fuse_finite_references(caps, delta, target, target_offset, rows, false)?;
    if !buffered_available_no_peek || !independent_cartesian_errors {
        return Ok(AdaptiveBufferedPlan::empty(
            "hold_unqualified_buffered_access",
        ));
    }
    let prior = fuse_finite_references(caps, delta, target, target_offset, &[], true)?;
    let Some(prior_width)=prior.worst_width() else{return Ok(AdaptiveBufferedPlan::empty(prior.status()));};
    let c = r(caps);
    let t = r(target);
    let (d, cut) = (Rat::from_f64(delta), Rat::from_f64(threshold));
    let mut branches = Vec::new();
    let mut adaptive = z();
    for low in [true, false] {
        let x = conditional(&c, &d, &t, &rows[0], &cut, low, &rows[1])?;
        let y = conditional(&c, &d, &t, &rows[0], &cut, low, &rows[2])?;
        let (idx, v) = match (x, y) {
            (Branch::Limited, _) | (_, Branch::Limited) => {
                return Ok(AdaptiveBufferedPlan::empty("hold_exact_work_limit"))
            }
            (Branch::Empty, Branch::Empty) => continue,
            (Branch::Valid(a), Branch::Valid(b)) => {
                if a.width <= b.width {
                    (1, a)
                } else {
                    (2, b)
                }
            }
            _ => return Err("Second operator changed scout reachability".into()),
        };
        adaptive = adaptive.max(v.width.clone());
        branches.push(AdaptiveBranch {
            side: if low { "LOW" } else { "HIGH" },
            selected_operator: idx,
            worst_width_cf: cf(&v.width),
            paths_cf: v.paths.map(|p| p.iter().map(cf).collect()),
            scout_reports_cf: v.scouts.map(|v| cf(&v)),
            common_report_cf: cf(&v.common),
        });
    }
    if branches.is_empty() {
        return Err("Exhaustive comparator has no possible side".into());
    }
    let mut best: Option<FusionWidth> = None;
    let mut ties = Vec::new();
    for pair in [[0, 1], [0, 2], [1, 2]] {
        let rs = pair.map(|i| rows[i].clone());
        let res = fuse_finite_references(caps, delta, target, target_offset, &rs, true)?;
        let Some(v)=res.worst_width() else{return Ok(AdaptiveBufferedPlan::empty("hold_exact_work_limit"));};
        if best.as_ref().map_or(true, |w| v < *w) {
            best = Some(v.clone());
            ties.clear();
        }
        if best.as_ref() == Some(&v) {
            ties.push(pair);
        }
    }
    let fixed = best.ok_or("Expected a fixed policy")?;
    let a = FusionWidth(adaptive);
    if a > prior_width || fixed > prior_width {
        return Err("Adding supported reports widened the prior".into());
    }
    Ok(AdaptiveBufferedPlan {
        status: "issued",
        prior_width_cf: Some(prior_width.cf()),
        adaptive_width_cf: Some(a.cf()),
        fixed_best_width_cf: Some(fixed.cf()),
        fixed_best_pairs: ties,
        strict_gain_over_fixed: Some(a < fixed),
        branches,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn rows(err: f64) -> [FiniteReferenceRow; 3] {
        [
            FiniteReferenceRow {
                coefficients: vec![0., 0., -1., -1.],
                raw_offset: 2.,
                error: [-err, err],
            },
            FiniteReferenceRow {
                coefficients: vec![0., -1., -1., -1.],
                raw_offset: 3.,
                error: [-err, err],
            },
            FiniteReferenceRow {
                coefficients: vec![0., 0., 0., -1.],
                raw_offset: 1.,
                error: [-err, err],
            },
        ]
    }
    fn plan(error: f64, threshold: f64, ok: bool) -> AdaptiveBufferedPlan {
        plan_adaptive_buffered(
            &[1.; 4],
            3.,
            &[0., -1., 0., -1.],
            2.,
            &rows(error),
            threshold,
            ok,
            true,
        )
        .unwrap()
    }
    #[test]
    fn comparator_bit_beats_any_full_resolution_fixed_pair() {
        let p = plan(0., 0.5, true);
        assert_eq!(p.fixed_best_width_cf, Some(cf(&Rat::from_i64(1))));
        assert_eq!(p.adaptive_width_cf, Some(cf(&Rat::from_f64(0.5))));
        assert_eq!(p.strict_gain_over_fixed, Some(true));
        assert_eq!(
            p.branches
                .iter()
                .map(|x| x.selected_operator)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
    }
    #[test]
    fn noisy_comparator_and_second_read_keep_native_error_bounds() {
        let p = plan(0.0625, 0.5, true);
        assert_eq!(p.adaptive_width_cf, Some(cf(&Rat::from_f64(0.6875))));
        assert_eq!(p.fixed_best_width_cf, Some(cf(&Rat::from_i64(1))));
    }
    #[test]
    fn impossible_branch_and_retrospective_access_are_not_issued() {
        let p = plan(0., -2., true);
        assert_eq!(p.branches.len(), 1);
        assert_eq!(p.branches[0].side, "HIGH");
        let p = plan(0., -2., false);
        assert_eq!(p.status, "hold_unqualified_buffered_access");
        assert!(p.branches.is_empty());
    }
}
