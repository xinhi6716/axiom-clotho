//! Physical-coordinate L1 comparators for endpoint forecasts.
use std::collections::BTreeMap;

/// Lower coordinate medians under one total vote per group and equal rows
/// within each group. No signed-log transform: the objective is raw L1.
pub fn read_coordinate_medians(rows: &[(String, Vec<f64>)]) -> Result<Vec<f64>, String> {
    let n = rows.first().ok_or("No median training data")?.1.len();
    if n == 0 || rows.iter().any(|(g,y)| g.trim().is_empty() || y.len()!=n || y.iter().any(|x| !x.is_finite())) {
        return Err("Invalid grouped median training rows".into());
    }
    let mut counts = BTreeMap::<&str,usize>::new();
    for (g,_) in rows { *counts.entry(g).or_default() += 1; }
    let half = counts.len() as f64 * 0.5;
    // At least one group: half >= 0.5, so subtracting two positive
    // binary64 encodings is exactly two representable steps downward.
    let cutoff = f64::from_bits(half.to_bits() - 2);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut pairs: Vec<_> = rows.iter().map(|(g,y)| (y[i],1.0/counts[g.as_str()] as f64)).collect();
        pairs.sort_unstable_by(|a,b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // Kahan summation limits rounding near a tied half-mass; accept a
        // tie within two ulps of the group half-mass.
        let mut sum = 0.0;
        let mut error = 0.0;
        for (v,w) in pairs {
            let a = w-error;
            let t = sum+a;
            error = (t-sum)-a;
            sum = t;
            if sum >= cutoff { out.push(v); break; }
        }
    }
    if out.len()!=n { return Err("Median mass could not be accumulated".into()); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinct_group_mass_and_lower_tie() {
        let mut rows = vec![("a".into(),vec![1.0,-1.0]);100];
        rows.push(("b".into(),vec![9.0,-9.0]));
        assert_eq!(read_coordinate_medians(&rows).unwrap(),vec![1.0,-9.0]);
        rows.push(("c".into(),vec![8.0,-8.0]));
        assert_eq!(read_coordinate_medians(&rows).unwrap(),vec![8.0,-8.0]);
        rows.reverse();
        assert_eq!(read_coordinate_medians(&rows).unwrap(),vec![8.0,-8.0]);
    }
    #[test]
    fn rejects_malformed_coordinates() {
        assert!(read_coordinate_medians(&[]).is_err());
        assert!(read_coordinate_medians(&[(" ".into(),vec![1.0])]).is_err());
        assert!(read_coordinate_medians(&[("g".into(),vec![f64::NAN])]).is_err());
        assert!(read_coordinate_medians(&[("h".into(),vec![1.0]),("g".into(),vec![1.0,2.0])]).is_err());
    }
}
