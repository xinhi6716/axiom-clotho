//! Retrospective support checks; these do not fit a discrepancy level.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandAudit {
    pub exact: usize,
    pub widened: usize,
    pub gained: usize,
    pub exact_contains: bool,
    pub widened_contains: bool,
}

type Pair = [Option<usize>; 2];

fn support_set(pairs: &[Pair]) -> Result<BTreeSet<Pair>, String> {
    if pairs.is_empty() {
        return Err("Acquired event-pair support cannot be empty".into());
    }
    let support: BTreeSet<_> = pairs.iter().copied().collect();
    if support.len() != pairs.len() {
        return Err("Duplicate acquired event pair".into());
    }
    Ok(support)
}

/// Audit one widened support against the zero-discrepancy support.
pub fn audit_band_support(
    zero: &[Pair],
    band: &[Pair],
    observed: Pair,
) -> Result<BandAudit, String> {
    let exact = support_set(zero)?;
    let widened = support_set(band)?;
    if !exact.is_subset(&widened) {
        return Err("Widened support excludes a zero-discrepancy event pair".into());
    }
    Ok(BandAudit {
        exact: exact.len(),
        widened: widened.len(),
        gained: widened.len() - exact.len(),
        exact_contains: exact.contains(&observed),
        widened_contains: widened.contains(&observed),
    })
}

/// First positive level whose support includes an observation missed at level
/// zero. This is a retrospective diagnostic, not a deployment choice. Since
/// only summaries are supplied, this checks necessary monotonicity conditions;
/// it does not establish subset relations between consecutive supports.
pub fn first_rescuing_level(levels: &[BandAudit]) -> Result<Option<usize>, String> {
    let zero = levels.first().ok_or("Expected a zero-discrepancy level")?;
    if zero.exact == 0 || zero.widened != zero.exact || zero.gained != 0
        || zero.widened_contains != zero.exact_contains
    {
        return Err("Invalid zero-discrepancy audit summary".into());
    }
    let mut prev = zero;
    let mut rescued = None;
    for (index, level) in levels.iter().enumerate().skip(1) {
        if level.exact != zero.exact
            || level.exact_contains != zero.exact_contains
            || level.widened.checked_sub(level.exact) != Some(level.gained)
            || level.widened < prev.widened
            || (prev.widened_contains && !level.widened_contains)
            || (prev.widened == level.widened && prev.widened_contains != level.widened_contains)
        {
            return Err("Inconsistent or non-nested discrepancy audit summaries".into());
        }
        if !zero.exact_contains && level.widened_contains && rescued.is_none() {
            rescued = Some(index);
        }
        prev = level;
    }
    Ok(rescued)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Pair = [None, None];
    const B: Pair = [Some(0), None];
    const C: Pair = [Some(0), Some(1)];

    #[test]
    fn set_order_is_immaterial_and_never_is_a_valid_event() {
        assert_eq!(
            audit_band_support(&[A, B], &[C, A, B], A).unwrap(),
            BandAudit {
                exact: 2,
                widened: 3,
                gained: 1,
                exact_contains: true,
                widened_contains: true,
            }
        );
        assert!(audit_band_support(&[A, B], &[A, C], B).is_err());
        assert!(audit_band_support(&[], &[A], A).is_err());
        assert!(audit_band_support(&[A], &[], A).is_err());
        assert!(audit_band_support(&[A, A], &[A, B], A).is_err());
        assert!(audit_band_support(&[A], &[A, B, B], A).is_err());
    }

    #[test]
    fn finds_first_rescue_only_from_a_missed_zero_level() {
        let build = |y| {
            [
                audit_band_support(&[A], &[A], y).unwrap(),
                audit_band_support(&[A], &[A, B], y).unwrap(),
                audit_band_support(&[A], &[A, B, C], y).unwrap(),
            ]
        };
        assert_eq!(first_rescuing_level(&build(A)).unwrap(), None);
        assert_eq!(first_rescuing_level(&build(B)).unwrap(), Some(1));
        assert_eq!(first_rescuing_level(&build(C)).unwrap(), Some(2));
        assert_eq!(first_rescuing_level(&build(C)[..2]).unwrap(), None);
    }

    #[test]
    fn rejects_incoherent_full_sequences_even_after_a_rescue() {
        let zero = audit_band_support(&[A], &[A], B).unwrap();
        let rescue = audit_band_support(&[A], &[A, B], B).unwrap();
        assert!(first_rescuing_level(&[]).is_err());
        assert!(first_rescuing_level(&[rescue]).is_err());
        assert!(first_rescuing_level(&[zero, rescue, zero]).is_err());
        assert!(first_rescuing_level(&[zero, rescue, BandAudit {
            widened_contains: false, ..rescue
        }]).is_err());
        assert!(first_rescuing_level(&[zero, BandAudit {
            widened_contains: true, ..zero
        }]).is_err());
        assert!(first_rescuing_level(&[zero, BandAudit {
            gained: 2, ..rescue
        }]).is_err());
    }
}
