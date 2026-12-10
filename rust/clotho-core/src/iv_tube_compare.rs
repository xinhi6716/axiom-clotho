//! Paired simultaneous-coverage and efficiency diagnostics on a frozen I–V grid.
//! The caller declares the complete device roster; missing knots must be None.
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct TubeCompareRow {
    pub group_id: String,
    pub device_id: String,
    pub observed: Vec<Option<f64>>,
    pub baseline: Vec<Option<[f64; 2]>>,
    pub candidate: Vec<Option<[f64; 2]>>,
}

#[derive(Debug, PartialEq)]
pub struct TubeCompare {
    pub groups: usize,
    pub devices: usize,
    pub knots_per_device: usize,
    pub baseline_group_covered: usize,
    pub baseline_group_known_miss: usize,
    pub baseline_group_unresolved: usize,
    pub candidate_group_covered: usize,
    pub candidate_group_known_miss: usize,
    pub candidate_group_unresolved: usize,
    /// A win is candidate covered and baseline known missed.
    pub paired_group_wins: usize,
    pub paired_group_losses: usize,
    pub paired_group_ties: usize,
    pub paired_group_unresolved: usize,
    /// Width means use only devices with all observed knots and both tubes.
    pub paired_width_devices: usize,
    pub baseline_mean_asinh_width: Option<f64>,
    pub candidate_mean_asinh_width: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Coverage {
    Covered,
    Unresolved,
    KnownMiss,
}

fn label(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && s.trim() == s && !s.chars().any(char::is_control)
}

fn z(y: f64, scale: f64) -> f64 {
    let q = y / scale;
    if q.is_finite() {
        let width_coordinate = q.asinh();
        if width_coordinate.is_finite() { return width_coordinate; }
    }
    // Either the ratio overflowed, or its finite magnitude overflowed
    // inside Rust 1.70's asinh. Both original operands are finite and
    // nonzero here, and log(2|q|) agrees with asinh(|q|) to working precision.
    (y.abs().ln() - scale.ln() + std::f64::consts::LN_2).copysign(y)
}

fn knot(truth: Option<f64>, band: Option<[f64; 2]>) -> Coverage {
    match (truth, band) {
        (Some(y), Some([lo, hi])) if y < lo || y > hi => Coverage::KnownMiss,
        (Some(_), Some(_)) => Coverage::Covered,
        _ => Coverage::Unresolved,
    }
}

/// Known misses dominate unknowns within a group. Paired coverage treats any
/// other unresolved group as unresolved, not as a tie, loss, or omission.
pub fn compare_tubes(rows: &[TubeCompareRow], current_scale: f64) -> Result<TubeCompare, String> {
    if !current_scale.is_finite() || current_scale <= 0.0 {
        return Err("Current scale must be finite and positive".into());
    }
    let n = rows.first().ok_or("Missing tube comparison roster")?.observed.len();
    if !(1..=20_000).contains(&rows.len()) || !(1..=1024).contains(&n) || rows.len() * n > 1_000_000 {
        return Err("Tube comparison roster exceeds size bounds".into());
    }

    let mut out = TubeCompare {
        groups: 0, devices: rows.len(), knots_per_device: n,
        baseline_group_covered: 0, baseline_group_known_miss: 0, baseline_group_unresolved: 0,
        candidate_group_covered: 0, candidate_group_known_miss: 0, candidate_group_unresolved: 0,
        paired_group_wins: 0, paired_group_losses: 0, paired_group_ties: 0,
        paired_group_unresolved: 0, paired_width_devices: 0, baseline_mean_asinh_width: None,
        candidate_mean_asinh_width: None,
    };
    let mut groups = BTreeMap::<&str, [Coverage; 2]>::new();
    let mut seen = BTreeSet::new();
    // Ensure identical floating aggregation order even if manifest rows are reordered.
    let mut widths = BTreeMap::<&str, [f64; 2]>::new();
    for row in rows {
        if !label(&row.group_id) || !label(&row.device_id) || !seen.insert(row.device_id.as_str()) {
            return Err("Invalid or repeated tube comparison device or group ID".into());
        }
        if row.observed.len() != n || row.baseline.len() != n || row.candidate.len() != n {
            return Err("Tube comparison vectors must match the complete ordered grid".into());
        }
        let mut device_pair_width = [0.0, 0.0];
        let mut complete = true;
        let state = groups.entry(&row.group_id).or_insert([Coverage::Covered; 2]);
        for ((truth, base), cand) in row.observed.iter().zip(&row.baseline).zip(&row.candidate) {
            if truth.is_some_and(|x| !x.is_finite())
                || [base, cand].into_iter().any(|b| {
                    b.is_some_and(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi)
                })
            {
                return Err("Nonfinite truth or malformed current bounds".into());
            }
            state[0] = state[0].max(knot(*truth, *base));
            state[1] = state[1].max(knot(*truth, *cand));
            if let (Some(_), Some([a, b]), Some([c, d])) = (truth, base, cand) {
                device_pair_width[0] += (z(*b, current_scale) - z(*a, current_scale)).max(0.0);
                device_pair_width[1] += (z(*d, current_scale) - z(*c, current_scale)).max(0.0);
            } else {
                complete = false;
            }
        }
        if complete {
            widths.insert(&row.device_id, device_pair_width.map(|x| x / n as f64));
        }
    }

    out.groups = groups.len();
    use Coverage::{Covered, KnownMiss, Unresolved};
    for [b, c] in groups.into_values() {
        match b {
            Covered => out.baseline_group_covered += 1,
            KnownMiss => out.baseline_group_known_miss += 1,
            Unresolved => out.baseline_group_unresolved += 1,
        }
        match c {
            Covered => out.candidate_group_covered += 1,
            KnownMiss => out.candidate_group_known_miss += 1,
            Unresolved => out.candidate_group_unresolved += 1,
        }
        match (b, c) {
            (Unresolved, _) | (_, Unresolved) => out.paired_group_unresolved += 1,
            (KnownMiss, Covered) => out.paired_group_wins += 1,
            (Covered, KnownMiss) => out.paired_group_losses += 1,
            _ => out.paired_group_ties += 1,
        }
    }
    out.paired_width_devices = widths.len();
    if !widths.is_empty() {
        for (i, mean) in [&mut out.baseline_mean_asinh_width, &mut out.candidate_mean_asinh_width]
            .into_iter().enumerate()
        {
            *mean = Some(widths.values().map(|x| x[i]).sum::<f64>() / widths.len() as f64);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_finite_ratios_do_not_report_zero_width() {
        let r = row("g", "d", &[Some(2.5)], &[Some([2.0, 3.0])], &[Some([-3.0, -2.0])]);
        let out = compare_tubes(&[r], f64::MIN_POSITIVE).unwrap();
        // At this scale asinh(3/s) - asinh(2/s) equals ln(3/2) to working precision.
        let expected = 1.5_f64.ln();
        for width in [out.baseline_mean_asinh_width, out.candidate_mean_asinh_width] {
            assert!((width.unwrap() - expected).abs() < 3e-13);
        }
    }

    fn row(g: &str, d: &str, y: &[Option<f64>], b: &[Option<[f64;2]>], c: &[Option<[f64;2]>]) -> TubeCompareRow {
        TubeCompareRow { group_id:g.into(), device_id:d.into(), observed:y.to_vec(), baseline:b.to_vec(), candidate:c.to_vec() }
    }

    #[test]
    fn paired_group_denominators_hold_missing_rows_and_known_misses() {
        let hit = Some([-1.0, 0.0]);
        let miss = Some([2.0, 3.0]);
        let y = [Some(0.0)];
        let rows = [
            row("g1","a",&y,&[miss],&[hit]),
            row("g1","b",&y,&[None],&[hit]),
            row("g2","c",&y,&[hit],&[miss]),
            row("g3","d",&[None],&[hit],&[hit]),
            row("g4","e",&y,&[None],&[miss]),
            row("g5","f",&y,&[hit],&[hit]),
            row("g6","g",&y,&[miss],&[miss]),
        ];
        let t = compare_tubes(&rows,1.0).unwrap();
        assert_eq!((t.groups,t.devices,t.knots_per_device,t.paired_width_devices), (6,7,1,4));
        assert_eq!((t.paired_group_wins,t.paired_group_losses,t.paired_group_ties,t.paired_group_unresolved), (1,1,2,2));
        assert_eq!((t.baseline_group_covered,t.baseline_group_known_miss,t.baseline_group_unresolved), (2,2,2));
        assert_eq!((t.candidate_group_covered,t.candidate_group_known_miss,t.candidate_group_unresolved), (2,3,1));
    }

    #[test]
    fn widths_same_device_set_exact_grid_and_order_invariant() {
        let y = [Some(0.0), Some(0.0)];
        let narrow = Some([-1.0,0.0]);
        let wide = Some([-1.0,1.0]);
        let mut rows = vec![
            row("g1","a",&y,&[wide,narrow],&[narrow,narrow]),
            row("g1","b",&y,&[wide,wide],&[None,narrow]),
            row("g2","c",&y,&[narrow,narrow],&[wide,narrow]),
        ];
        let before = compare_tubes(&rows,1.0).unwrap();
        assert_eq!(before.paired_width_devices, 2);
        let expected = 1.25 * 1.0_f64.asinh();
        assert_eq!(before.baseline_mean_asinh_width, Some(expected));
        assert_eq!(before.candidate_mean_asinh_width, Some(expected));
        rows.reverse();
        assert_eq!(compare_tubes(&rows,1.0).unwrap(), before);
    }

    #[test]
    fn missing_all_widths_and_finite_extreme_signed_values() {
        let m = f64::MAX;
        let a = [Some([-m,m])];
        let t = compare_tubes(&[row("g","d",&[None],&a,&a)],f64::from_bits(1)).unwrap();
        assert_eq!(t.paired_width_devices,0);
        assert_eq!(t.candidate_mean_asinh_width,None);
        let t = compare_tubes(&[row("g","d",&[Some(0.0)],&a,&a)],f64::from_bits(1)).unwrap();
        let w = t.candidate_mean_asinh_width.unwrap();
        assert!(w.is_finite() && w > 2500.0);
    }

    #[test]
    fn invalid_rows_never_hide_behind_known_miss() {
        let y = [Some(0.0), Some(0.0)];
        assert!(compare_tubes(&[],1.0).is_err());
        for invalid in [[2.0,1.0], [0.0,f64::INFINITY], [f64::NAN,1.0]] {
            assert!(compare_tubes(&[
                row("g","d",&y,&[Some([1.0,2.0]),Some(invalid)],&[None,None])
            ],1.0).is_err());
        }
        let duplicate = |g| row(g,"d",&y,&[None,None],&[None,None]);
        assert!(compare_tubes(&[duplicate("a"),duplicate("b")],1.0).is_err());
        assert!(compare_tubes(&[duplicate("g")],0.0).is_err());
        assert!(compare_tubes(&[row("g","d",&y,&[None],&[None,None])],1.0).is_err());
    }
}
