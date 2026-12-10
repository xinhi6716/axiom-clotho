//! Train-only geometry scaling from physical diameter anchor summaries.
//! Slot-local power laws are a diagnostic, not a claim of a device mechanism.

#[derive(Clone, Debug, PartialEq)]
pub struct DiameterAnchor {
    pub diameter_um: f64,
    pub current_a: Vec<f64>,
}

/// Natural log of hi/lo for positive ordered inputs, keeping the precision of
/// one-ULP differences when their individual logs would collapse together.
fn log_increase(hi: f64, lo: f64) -> f64 {
    let excess = (hi - lo) / lo;
    if excess.is_finite() {
        excess.ln_1p()
    } else {
        hi.ln() - lo.ln()
    }
}

fn log_change(target: f64, base: f64) -> f64 {
    if target >= base {
        log_increase(target, base)
    } else {
        -log_increase(base, target)
    }
}

/// For each exactly aligned knot, use the lower median of pairwise log-magnitude
/// slopes and restrict it to [0, 2]. Each diameter appears once by contract;
/// devices at the same nominal diameter must be summarized by the caller.
/// Missing exponent means fewer than two diameters, a sign disagreement, a zero,
/// or a below-floor anchor. Input shape and nonfinite values are hard errors.
pub fn fit_anchor_exponents(
    anchors: &[DiameterAnchor],
    floor_a: f64,
) -> Result<Vec<Option<f64>>, String> {
    if !(1..=64).contains(&anchors.len()) || !floor_a.is_finite() || floor_a <= 0.0 {
        return Err("Expected 1–64 anchors and a positive finite amplitude floor".into());
    }
    let slots = anchors[0].current_a.len();
    if !(1..=1024).contains(&slots)
        || anchors.iter().any(|a| {
            !a.diameter_um.is_finite()
                || a.diameter_um <= 0.0
                || a.current_a.len() != slots
                || a.current_a.iter().any(|i| !i.is_finite())
        })
    {
        return Err("Invalid diameter anchor or current grid".into());
    }
    let mut ordered: Vec<_> = anchors.iter().collect();
    ordered.sort_unstable_by(|a, b| a.diameter_um.total_cmp(&b.diameter_um));
    if ordered.windows(2).any(|w| w[0].diameter_um == w[1].diameter_um) {
        return Err("Multiple summaries for the same nominal diameter".into());
    }
    if ordered.len() == 1 {
        return Ok(vec![None; slots]);
    }
    let mut pairs = Vec::new();
    for k in 0..ordered.len() {
        for j in 0..k {
            let dx = log_increase(ordered[k].diameter_um, ordered[j].diameter_um);
            if !dx.is_finite() || dx <= 0.0 {
                return Err("Unresolved diameter ratio".into());
            }
            pairs.push((j, k, dx));
        }
    }
    let mut out = Vec::with_capacity(slots);
    let mut slopes = Vec::with_capacity(pairs.len());
    for i in 0..slots {
        let neg = ordered[0].current_a[i].is_sign_negative();
        if ordered
            .iter()
            .any(|a| a.current_a[i].abs() < floor_a || a.current_a[i].is_sign_negative() != neg)
        {
            out.push(None);
            continue;
        }
        slopes.clear();
        for &(j, k, dx) in &pairs {
            let dy = log_change(ordered[k].current_a[i].abs(), ordered[j].current_a[i].abs());
            slopes.push((dy / dx).clamp(0.0, 2.0));
        }
        // Clipping is monotone so taking the median of clipped slopes is
        // equivalent to clipping the selected slope, including overflow.
        let rank = (slopes.len() - 1) / 2;
        let (_, selected, _) = slopes.select_nth_unstable_by(rank, f64::total_cmp);
        out.push(Some(*selected));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(diameter_um: f64, current_a: &[f64]) -> DiameterAnchor {
        DiameterAnchor { diameter_um, current_a: current_a.to_vec() }
    }

    #[test]
    fn recovers_linear_and_area_exponents_in_both_current_signs() {
        let anchors = [a(25., &[1., -1., 8., -1.]), a(50., &[2., -4., 4., -16.])];
        let p = fit_anchor_exponents(&anchors, 0.5).unwrap();
        assert_eq!(p, vec![Some(1.), Some(2.), Some(0.), Some(2.)]);
    }

    #[test]
    fn disposition_by_slot_and_by_diameter_support() {
        let first = a(25., &[1., 1., 0., 1e-5, -1.]);
        let other = a(50., &[2., -2., 1., 9e-5, -2.]);
        assert_eq!(fit_anchor_exponents(&[first.clone()], 1e-4).unwrap(), vec![None; 5]);
        assert_eq!(
            fit_anchor_exponents(&[first.clone(), other], 1e-4).unwrap(),
            vec![Some(1.), None, None, None, Some(1.)]
        );
        assert!(fit_anchor_exponents(&[first.clone(), first], 1e-4).is_err());
        assert!(fit_anchor_exponents(&[a(25., &[f64::INFINITY])], 1e-4).is_err());
        assert!(fit_anchor_exponents(&[a(0., &[1.])], 1e-4).is_err());
    }

    #[test]
    fn lower_median_is_invariant_to_anchor_order() {
        let mut anchors = [a(1., &[1.]), a(2., &[2.]), a(4., &[32.]), a(8., &[8.])];
        let p = fit_anchor_exponents(&anchors, 1.).unwrap();
        // Pair slopes: 1, 2.5, 1, 4, 1, -2. Lower median 1.
        assert_eq!(p, vec![Some(1.)]);
        anchors.reverse();
        assert_eq!(fit_anchor_exponents(&anchors, 1.).unwrap(), p);
    }

    #[test]
    fn extreme_and_adjacent_diameter_inputs_stay_distinct() {
        let tiny = f64::from_bits(1);
        let close = f64::from_bits(f64::MAX.to_bits() - 1);
        for (lo, hi) in [(tiny, f64::MAX), (close, f64::MAX)] {
            let p = fit_anchor_exponents(&[a(lo, &[lo]), a(hi, &[hi])], tiny).unwrap();
            assert_eq!(p, vec![Some(1.)]);
        }
    }
}
