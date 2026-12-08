//! Exact acquired voltage keys for same-voltage paired positive-branch reads.
//!
//! Sweep direction is an acquisition label, not an ON/OFF state assignment.

#[derive(Clone, Debug, PartialEq)]
pub struct IvReadPlan {
    pub voltage_v: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadCoordinate {
    pub voltage_v: f64,
    pub up_index: usize,
    pub down_index: usize,
}

impl IvReadPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.voltage_v.is_empty() {
            return Err("read plan must specify at least one voltage".into());
        }
        if self.voltage_v.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("read plan voltages must be positive and finite".into());
        }
        if self.voltage_v.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("read plan voltages must be strictly increasing".into());
        }
        Ok(())
    }

    /// Locate both required positive sweep branches at each exact voltage.
    ///
    /// An adjacent floating-point value is not a match. Other grid entries
    /// are not used, and returned indices refer to the original grid order.
    pub fn locate(&self, grid: &[(String, f64)]) -> Result<Vec<ReadCoordinate>, String> {
        self.validate()?;
        let mut matches = vec![[None; 2]; self.voltage_v.len()];
        for (index, (branch, voltage)) in grid.iter().enumerate() {
            let slot = match branch.as_str() {
                "pos_up" => 0,
                "pos_down" => 1,
                _ => continue,
            };
            // Positive finite IEEE-754 keys are ordered by bit pattern.
            if let Ok(key) = self.voltage_v.binary_search_by_key(&voltage.to_bits(), |v| v.to_bits())
            {
                if matches[key][slot].replace(index).is_some() {
                    return Err(format!("duplicate {branch} coordinate at {voltage} V"));
                }
            }
        }
        self.voltage_v
            .iter()
            .copied()
            .zip(matches)
            .map(|(voltage_v, [up, down])| {
                let up_index = up.ok_or_else(|| format!("missing pos_up coordinate at {voltage_v} V"))?;
                let down_index = down.ok_or_else(|| format!("missing pos_down coordinate at {voltage_v} V"))?;
                Ok(ReadCoordinate { voltage_v, up_index, down_index })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: &[(&str, f64)]) -> Vec<(String, f64)> {
        rows.iter().map(|(b, v)| ((*b).into(), *v)).collect()
    }

    #[test]
    fn validates_order_and_rejects_empty_nonfinite_and_nonpositive_plans() {
        for voltage_v in [
            vec![], vec![0.0], vec![-0.0], vec![-0.1], vec![f64::NAN],
            vec![f64::INFINITY], vec![0.3, 0.1], vec![0.3, 0.3],
        ] {
            assert!(IvReadPlan { voltage_v }.validate().is_err());
        }
        assert!(IvReadPlan { voltage_v: vec![0.1, 0.3] }.validate().is_ok());
    }

    #[test]
    fn locates_only_the_positive_branches_in_plan_order() {
        let plan = IvReadPlan { voltage_v: vec![0.1, 0.3] };
        let actual = plan.locate(&grid(&[
            ("pos_down", 0.3), ("neg_up", 0.1), ("pos_up", 0.3),
            ("pos_up", 0.1), ("pos_down", 0.1), ("pos_down", 0.2),
        ])).unwrap();
        assert_eq!(actual, vec![
            ReadCoordinate { voltage_v: 0.1, up_index: 3, down_index: 4 },
            ReadCoordinate { voltage_v: 0.3, up_index: 2, down_index: 0 },
        ]);
    }

    #[test]
    fn rejects_nearby_substitutions_wrong_branch_and_ambiguous_matches() {
        let target: f64 = 0.1;
        let nearby = f64::from_bits(target.to_bits() + 1);
        let plan = IvReadPlan { voltage_v: vec![target] };
        let missing = plan.locate(&grid(&[
            ("pos_down", target), ("pos_up", nearby), ("neg_up", target),
        ])).unwrap_err();
        assert!(missing.contains("missing pos_up"));
        for branch in ["pos_up", "pos_down"] {
            let duplicate = plan.locate(&grid(&[
                ("pos_up", target), ("pos_down", target), (branch, target),
            ])).unwrap_err();
            assert!(duplicate.contains(&format!("duplicate {branch}")));
        }
    }
}
