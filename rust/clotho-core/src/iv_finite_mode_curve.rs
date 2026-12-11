//! A single catalogue mode is shared by every knot and repeat of an owner.
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
pub type Curves = Vec<Vec<Vec<f64>>>;
pub fn check(c: &Curves) -> Result<(), &'static str> {
    if !(2..=8).contains(&c.len())
        || !(1..=16).contains(&c[0].len())
        || !(2..=128).contains(&c[0][0].len())
        || c.iter().any(|m| {
            m.len() != c[0].len()
                || m.iter()
                    .any(|r| r.len() != c[0][0].len() || r.iter().any(|v| !v.is_finite()))
        })
    {
        return Err("expected common complete mode/repeat/knot grid");
    }
    Ok(())
}
fn raw(c: &Curves, y: &[Vec<f64>]) -> Result<(Vec<Rat>, Rat), &'static str> {
    check(c)?;
    if y.len() != c[0].len()
        || y.iter()
            .zip(&c[0])
            .any(|(a, b)| a.len() != b.len() || a.iter().any(|v| !v.is_finite()))
    {
        return Err("incomplete or nonfinite observed curve");
    }
    let f = Rat::from_f64;
    let mut a = vec![n(0); c.len()];
    let mut m = n(0);
    for (i, row) in y.iter().enumerate() {
        for (j, x) in row.iter().enumerate() {
            let e: Vec<_> = c
                .iter()
                .map(|m| {
                    let v = f(*x).sub(&f(m[i][j]));
                    v.clone().max(n(0).sub(&v))
                })
                .collect();
            for (w, v) in a.iter_mut().zip(&e) {
                *w = w.clone().max(v.clone());
            }
            m = m.max(e.into_iter().min().unwrap());
        }
    }
    Ok((a, m))
}
pub struct Calibration<'a> {
    pub curves: &'a Curves,
    pub truth: &'a [Vec<f64>],
}
pub type Cutoff = Option<[Exact; 2]>;
pub fn rank(n: usize, [p, q]: [u32; 2]) -> Result<usize, &'static str> {
    if !(1..=256).contains(&n) || p == 0 || p >= q {
        return Err("invalid owner count or coverage");
    }
    Ok(((u64::from(p) * (n as u64 + 1) + u64::from(q) - 1) / u64::from(q)) as usize)
}
pub fn fit(c: &[Calibration<'_>], level: [u32; 2]) -> Result<(usize, Cutoff), &'static str> {
    let k = rank(c.len(), level)?;
    let mut xs = Vec::new();
    let mut ms = Vec::new();
    for row in c {
        let (a, b) = raw(row.curves, row.truth)?;
        xs.push(a.into_iter().min().unwrap());
        ms.push(b);
    }
    xs.sort();
    ms.sort();
    Ok((
        k,
        xs.get(k - 1)
            .zip(ms.get(k - 1))
            .map(|(a, b)| [cf(a), cf(b)]),
    ))
}
fn restore(w: &Exact) -> Result<Rat, &'static str> {
    let p = &w.1;
    if w.0
        || p.is_empty()
        || p.len() > 4096
        || p.iter().map(String::len).sum::<usize>() > 8192
        || p.iter().enumerate().any(|(i, s)| {
            s.is_empty()
                || !s.bytes().all(|b| matches!(b, b'0' | b'1'))
                || (s.starts_with('0') && (i > 0 || s.len() != 1))
        })
    {
        return Err("invalid nonnegative canonical CF");
    }
    let mut x = n(0);
    for (i, s) in p.iter().rev().enumerate() {
        let t = s
            .bytes()
            .fold(n(0), |a, b| a.add(&a).add(&n(i64::from(b - b'0'))));
        x = if i == 0 { t } else { t.add(&n(1).div(&x)) };
    }
    if &cf(&x) != w {
        return Err("noncanonical cutoff");
    }
    Ok(x)
}
pub fn check_cutoffs(cutoffs: &[Exact; 2]) -> Result<(), &'static str> {
    let a = restore(&cutoffs[0])?;
    let b = restore(&cutoffs[1])?;
    if b > a {
        return Err("marginal control cutoff exceeds shared cutoff");
    }
    Ok(())
}
pub struct Scores {
    pub survivors: Vec<usize>,
    pub per_mode: Vec<Exact>,
    pub marginal: Exact,
    pub marginal_at_shared: bool,
    pub marginal_at_own: bool,
}
pub fn score(c: &Curves, y: &[Vec<f64>], cutoffs: &[Exact; 2]) -> Result<Scores, &'static str> {
    let (a, b) = (restore(&cutoffs[0])?, restore(&cutoffs[1])?);
    if b > a {
        return Err("marginal control cutoff exceeds shared cutoff");
    }
    let (xs, m) = raw(c, y)?;
    Ok(Scores {
        survivors: xs
            .iter()
            .enumerate()
            .filter_map(|(i, x)| (x <= &a).then_some(i))
            .collect(),
        per_mode: xs.iter().map(cf).collect(),
        marginal: cf(&m),
        marginal_at_shared: m <= a,
        marginal_at_own: m <= b,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impossible_switch_across_repeats() {
        let c = vec![vec![vec![0., 10.]; 2], vec![vec![10., 0.]; 2]];
        let y = vec![vec![0., 10.], vec![10., 0.]];
        let (_, v) = fit(
            &[Calibration {
                curves: &c,
                truth: &y,
            }],
            [1, 2],
        )
        .unwrap();
        assert_eq!(v.unwrap(), [cf(&n(10)), cf(&n(0))]);
        let s = score(&c, &y, &[cf(&n(0)), cf(&n(0))]).unwrap();
        assert!(s.survivors.is_empty() && s.marginal_at_own && s.marginal_at_shared);
        assert!(fit(
            &[Calibration {
                curves: &c,
                truth: &y
            }],
            [9, 10]
        )
        .unwrap()
        .1
        .is_none());
    }
}
