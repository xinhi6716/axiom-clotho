//! Structural verification of declared leave-one-device-out training rosters.
//! Membership alone cannot prove that a supplied forecast was actually fit
//! using the declared rows, nor can it resolve aliases for a physical device.
use std::collections::BTreeSet;

pub struct PoolDevice {
    pub device_id: String,
    pub group_id: String,
}

pub struct PoolFold {
    pub held_device_id: String,
    pub training_device_ids: Vec<String>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 256 && id.trim() == id && !id.chars().any(char::is_control)
}

/// Require exactly one complete training complement per held device.
/// Group IDs are required, but this is device holdout, not group holdout.
pub fn validate_pool_folds(devices: &[PoolDevice], folds: &[PoolFold]) -> Result<(), String> {
    let n = devices.len();
    if !(2..=256).contains(&n) || folds.len() != n {
        return Err("Expected one inner fold per device in a roster of 2 to 256 devices".into());
    }
    let mut roster = BTreeSet::new();
    for device in devices {
        if !valid_id(&device.device_id) || !valid_id(&device.group_id)
            || !roster.insert(device.device_id.as_str())
        {
            return Err("Invalid or duplicate inner-pool device or invalid group identity".into());
        }
    }
    let mut held = BTreeSet::new();
    for fold in folds {
        let d = fold.held_device_id.as_str();
        if !roster.contains(d) || !held.insert(d) || fold.training_device_ids.len() != n - 1 {
            return Err("Inner held-device roster is incomplete, nonunique, or out of scope".into());
        }
        let mut seen = BTreeSet::new();
        for id in &fold.training_device_ids {
            let id = id.as_str();
            if id == d || !roster.contains(id) || !seen.insert(id) {
                return Err("Inner training roster is not the exact held-device complement".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> (Vec<PoolDevice>, Vec<PoolFold>) {
        let ids = ["a", "b", "c", "d"];
        let ds = ids.iter().enumerate().map(|(i, id)| PoolDevice {
            device_id: (*id).into(),
            group_id: if i == 3 { "b" } else { "a" }.into(),
        }).collect();
        let fs = ids.iter().map(|&held| PoolFold {
            held_device_id: held.into(),
            training_device_ids: ids.iter().rev().filter(|&&id| id != held)
                .map(|&id| id.into()).collect(),
        }).collect();
        (ds, fs)
    }

    #[test]
    fn exact_complement_allows_arbitrary_order_and_same_group() {
        let (mut d, mut f) = example();
        d.reverse();
        f.rotate_left(2);
        assert!(validate_pool_folds(&d, &f).is_ok());
    }

    #[test]
    fn catches_missing_fold_and_duplicate_hold() {
        let (d, mut f) = example();
        assert!(validate_pool_folds(&d, &f[1..]).is_err());
        f[0].held_device_id = f[1].held_device_id.clone();
        assert!(validate_pool_folds(&d, &f).is_err());
    }

    #[test]
    fn rejects_duplicates_leakage_and_substitution_despite_correct_count() {
        for bad in ["a", "c", "external"] {
            let (d, mut f) = example();
            f[0].training_device_ids[0] = bad.into();
            assert!(validate_pool_folds(&d, &f).is_err(), "{bad}");
        }
    }

    #[test]
    fn invalid_identities_and_too_small_roster_reject() {
        let (mut d, mut f) = example();
        assert!(validate_pool_folds(&d[..1], &f[..1]).is_err());
        d[0].group_id = " ".into();
        assert!(validate_pool_folds(&d, &f).is_err());
        d[0].group_id = "a".into();
        d[0].device_id = "d".into();
        assert!(validate_pool_folds(&d, &f).is_err());
        d[0].device_id = "a".into();
        f[0].training_device_ids.pop();
        assert!(validate_pool_folds(&d, &f).is_err());
    }
}
