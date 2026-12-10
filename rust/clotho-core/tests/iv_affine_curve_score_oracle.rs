//! Independent small-integer 2-D vertex oracle (no exact-envelope code).
use clotho_core::iv_affine_gain_target::{
    curve_score::{score, HardRow},
    Band,
};
use clotho_core::iv_short_clock_moments::Exact;
type H = (i128, i128, i128); // a*g + b*t <= c
fn band(x: i64, y: i64) -> Band {
    [[x, 1], [y, 1]]
}
fn append(h: &mut Vec<H>, r: &HardRow) {
    let nums = |b: Band| (i128::from(b[0][0]), i128::from(b[1][0]));
    let ((d0, d1), (r0, r1), (l0, l1)) = (nums(r.0), nums(r.1), nums(r.2));
    h.push((-r1, -1, l1 - d0));
    h.push((r0, 1, d1 - l0));
}
fn vertices(h: &[H]) -> Vec<(i128, i128, i128)> {
    let mut v = Vec::new();
    for (i, &(a, b, c)) in h.iter().enumerate() {
        for &(p, q, r) in &h[..i] {
            let det = a * q - p * b;
            if det == 0 {
                continue;
            }
            let sign = det.signum();
            let z = det.abs();
            let x = (c * q - r * b) * sign;
            let y = (a * r - p * c) * sign;
            if h.iter().all(|&(j, k, l)| j * x + k * y <= l * z) {
                v.push((x, y, z));
            }
        }
    }
    v
}
fn decode(x: &Exact) -> (i128, i128) {
    let (mut n, mut d) = (1, 0);
    for s in x.1.iter().rev() {
        (n, d) = (i128::from_str_radix(s, 2).unwrap() * n + d, n);
    }
    (if x.0 { -n } else { n }, d)
}
fn next(s: &mut u64, m: i64) -> i64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 33) % (m as u64)) as i64
}
fn row(s: &mut u64, g: i64, b: i64) -> HardRow {
    let r = next(s, 9) - 4;
    let l = next(s, 7) - 3;
    let d = l + g * r + b;
    (
        band(d - next(s, 2), d + next(s, 2)),
        band(r - next(s, 2), r + next(s, 2)),
        band(l - next(s, 2), l + next(s, 2)),
    )
}
#[test]
fn vertex_oracle_checks_all_marginals_joint_gain_extrema_and_one_shared_witness() {
    let mut seed = 449137;
    let mut accepted = 0;
    let mut rejected = 0;
    let mut mixed = 0;
    for i in 0..192 {
        let pg = 2;
        let pb = -1;
        let past = (0..3).map(|_| row(&mut seed, pg, pb)).collect::<Vec<_>>();
        let mut held = Vec::new();
        for j in 0..3 {
            let (g, b) = match i % 4 {
                0 => (pg, pb),
                1 if j == 2 => (pg + 2, pb - 1),
                2 if j != 1 => (pg + 1, pb + 2),
                3 => (1 + next(&mut seed, 4), next(&mut seed, 7) - 3),
                _ => (pg, pb),
            };
            held.push(row(&mut seed, g, b));
        }
        let mut h = vec![(-1, 0, -1), (1, 0, 4), (0, -1, 3), (0, 1, 3)];
        for r in &past {
            append(&mut h, r);
        }
        let actual = score(band(1, 4), band(-3, 3), &past, &held)
            .unwrap()
            .expect("synthetic prior has witness");
        for (m, r) in actual.pointwise.iter().zip(&held) {
            let mut one = h.clone();
            append(&mut one, r);
            assert_eq!(*m, !vertices(&one).is_empty());
        }
        for r in &held {
            append(&mut h, r);
        }
        let v = vertices(&h);
        match actual.common {
            Some(w) => {
                accepted += 1;
                assert!(!v.is_empty());
                let lo = v
                    .iter()
                    .min_by(|a, b| (a.0 * b.2).cmp(&(b.0 * a.2)))
                    .unwrap();
                let hi = v
                    .iter()
                    .max_by(|a, b| (a.0 * b.2).cmp(&(b.0 * a.2)))
                    .unwrap();
                for (cf, want) in w.gain_support_cf.iter().zip([lo, hi]) {
                    let (n, d) = decode(cf);
                    assert_eq!(n * want.2, d * want.0);
                }
                let (gn, gd) = decode(&w.gain_cf);
                let (bn, bd) = decode(&w.offset_cf);
                assert!(h
                    .iter()
                    .all(|&(a, b, c)| a * gn * bd + b * bn * gd <= c * gd * bd));
            }
            None => {
                assert!(v.is_empty());
                rejected += 1;
                if actual.pointwise.iter().all(|x| *x) {
                    mixed += 1;
                }
            }
        }
    }
    assert!(
        accepted > 0 && rejected > 0 && mixed > 0,
        "{} accepted, {} rejected, {} all-marginal",
        accepted,
        rejected,
        mixed
    );
}
