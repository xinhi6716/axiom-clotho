//! Detached convex endpoint probability pools for cold and history-aware queries.

const SUM_TOLERANCE: f64 = 1.0e-10;

fn probability_mass(values: &[f64]) -> Result<f64, String> {
    // Compensated sum of nonnegative mass in fixed bin order.
    let (mut sum, mut correction) = (0.0, 0.0);
    for &x in values {
        if !x.is_finite() || !(0.0..=1.0).contains(&x) {
            return Err("Probability entries must be finite and in [0,1]".into());
        }
        let adjusted = x - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    if !sum.is_finite() || (sum - 1.0).abs() > SUM_TOLERANCE {
        return Err("Probability entries must sum to one".into());
    }
    Ok(sum)
}

fn check_pmfs(pmfs: &[Vec<f64>; 3]) -> Result<usize, String> {
    let n = pmfs[0].len();
    if !(2..=512).contains(&n) || pmfs.iter().any(|p| p.len() != n) {
        return Err("Pool inputs must have the same 2 to 512 ordered bins".into());
    }
    for p in pmfs {
        probability_mass(p)?;
    }
    Ok(n)
}

/// Combine three same-target PMFs with one frozen simplex weight vector.
/// All components are checked, even when the weight is zero. No smoothing is
/// used; a bin with no mass in any active component stays exactly zero.
pub fn mix_endpoint(weights: [f64; 3], pmfs: &[Vec<f64>; 3]) -> Result<Vec<f64>, String> {
    let weight_sum = probability_mass(&weights)?;
    let n = check_pmfs(pmfs)?;
    let mut active = weights.iter().enumerate().filter_map(|(i, &w)| (w > 0.0).then_some(i));
    let first = active.next().ok_or("A pool needs at least one active component")?;
    if active.all(|i| pmfs[i] == pmfs[first]) {
        // Includes one-hot weights. Preserve the input bit for bit, including
        // rounding already accepted by the declared PMF mass tolerance.
        return Ok(pmfs[first].clone());
    }

    let mut mixed = Vec::with_capacity(n);
    for j in 0..n {
        let z = (weights[0] * pmfs[0][j] + weights[1] * pmfs[1][j])
            + weights[2] * pmfs[2][j];
        // Convex arithmetic may overshoot the exact endpoint by one rounding
        // unit; the already-validated source bins are bounded.
        mixed.push((z / weight_sum).min(1.0));
    }
    // Check the mixed mass *before* renormalizing: only small rounding or
    // accepted source mass error is corrected, not an unrelated vector.
    let mass = probability_mass(&mixed)?;
    for z in &mut mixed {
        *z = (*z / mass).min(1.0);
    }
    probability_mass(&mixed)?;
    Ok(mixed)
}

/// No prior observation means no inferred warm components. Return the
/// independently supplied cold-start PMF without changing it.
pub fn mix_warm_endpoint(
    weights: [f64; 3],
    components: Option<&[Vec<f64>; 3]>,
    cold: &[f64],
) -> Result<Vec<f64>, String> {
    if !(2..=512).contains(&cold.len()) {
        return Err("Cold prediction must have 2 to 512 ordered bins".into());
    }
    probability_mass(cold)?;
    match components {
        None => {
            probability_mass(&weights)?;
            Ok(cold.to_vec())
        }
        Some(pmfs) if pmfs[0].len() == cold.len() => mix_endpoint(weights, pmfs),
        Some(_) => Err("Cold and warm forecasts must share ordered bins".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixture_and_zeros() {
        let p = [vec![0.0, 0.25, 0.75], vec![0.0, 0.5, 0.5], vec![1.0, 0.0, 0.0]];
        assert_eq!(mix_endpoint([0.5, 0.5, 0.0], &p).unwrap(), [0.0, 0.375, 0.625]);
        assert_eq!(mix_endpoint([0.0, 0.0, 1.0], &p).unwrap(), p[2]);
        let mixed = mix_endpoint([0.5, 0.25, 0.25], &p).unwrap();
        assert_eq!(mixed, [0.25, 0.25, 0.5]);
    }

    #[test]
    fn preserves_identical_active_bins() {
        let p = vec![-0.0, 0.20000000001, 0.8];
        let inputs = [p.clone(), p.clone(), vec![0.5, 0.25, 0.25]];
        let output = mix_endpoint([0.2, 0.8, 0.0], &inputs).unwrap();
        assert_eq!(output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   p.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn rejects_invalid_inactive_and_cold_inputs() {
        let mut p = [vec![0.0, 1.0], vec![0.5, 0.5], vec![f64::NAN, 0.0]];
        assert!(mix_endpoint([1.0, 0.0, 0.0], &p).is_err());
        p[2] = vec![0.0, 1.0];
        assert!(mix_endpoint([1.0, 0.05, 0.0], &p).is_err());
        assert!(mix_endpoint([1.0, f64::INFINITY, 0.0], &p).is_err());
        assert!(mix_warm_endpoint([1.0, 0.0, 0.0], Some(&p), &[0.2, 0.2]).is_err());
        assert!(mix_warm_endpoint([1.0, 0.0, 0.0], Some(&p), &[0.2, 0.3, 0.5]).is_err());
        assert!(mix_warm_endpoint([0.0, 0.0, 0.0], None, &[1.0, 0.0]).is_err());
        assert_eq!(mix_warm_endpoint([1.0, 0.0, 0.0], None, &[0.8, 0.2]).unwrap(), [0.8, 0.2]);
    }

    #[test]
    fn tolerance_does_not_turn_into_arbitrary_weight_normalization() {
        let p = [vec![0.2, 0.8], vec![0.6, 0.400000000004], vec![0.7, 0.3]];
        let r = mix_endpoint([0.25, 0.5, 0.250000000004], &p).unwrap();
        assert!((r.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(mix_endpoint([0.25, 0.5, 0.25000001], &p).is_err());
    }
}
