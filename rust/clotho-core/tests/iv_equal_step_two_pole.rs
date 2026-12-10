use clotho_core::iv_equal_step_two_pole::{audit, Design};

const ZERO: [i64; 2] = [0, 1];
const BOXES: [[[i64; 2]; 2]; 5] = [[ZERO; 2]; 5];
fn design() -> Design {
    Design {
        sample_ticks: [11, 15, 19, 23, 27],
        step_s: [1, 4],
        pole_ratios: [[1, 4], [1, 2]],
        curvature_cap: [1, 1],
    }
}

#[test]
fn best_joint_kernel_open_boundary_and_closed_independent_relaxation() {
    let d = design();
    for (last, ok, relaxed) in [
        ([75, 56], false, true),
        ([74, 56], true, true),
        ([-75, 56], false, true),
        ([-74, 56], true, true),
        ([15, 8], false, true),
        ([16, 8], false, false),
    ] {
        let c = audit(&d, [ZERO, ZERO, ZERO, ZERO, last], BOXES).unwrap();
        assert_eq!(
            c.curvature_radius_cf,
            (
                false,
                vec!["1".into(), "10".into(), "1".into(), "10010".into()]
            )
        );
        assert_eq!(
            c.independent_radius_cf,
            (false, vec!["1".into(), "1".into(), "111".into()])
        );
        assert!(!c.endpoints_attained);
        assert_eq!((c.compatible, c.independent_compatible), (ok, relaxed));
    }
}

#[test]
fn pure_fixture_survives_first_four_single_pole_alias_and_noisy_signed_reports() {
    let mut d = design();
    d.pole_ratios[1] = [3, 4];
    d.curvature_cap = ZERO;
    let y = [[2, 1], [1, 1], [5, 8], [7, 16], [41, 128]];
    let baseline = audit(&d, y, BOXES).unwrap();
    assert!(baseline.compatible && baseline.endpoints_attained);
    d.pole_ratios.reverse();
    assert_eq!(audit(&d, y, BOXES).unwrap(), baseline);
    // Last report has +1/128 error and the second report +1/128.
    let mut noisy = y;
    noisy[4] = [42, 128];
    noisy[1] = [129, 128];
    let mut errors = BOXES;
    errors[1] = [[1, 128], [2, 128]];
    errors[4] = [[-1, 128], [1, 128]];
    let c = audit(&d, noisy, errors).unwrap();
    assert!(c.compatible && c.endpoints_attained);
    assert_eq!(c.observed_contrast_cf, c.support_cf[1]);
    assert!(!audit(&d, noisy, BOXES).unwrap().compatible);
}

#[test]
fn equivalent_tick_units_preserve_support_and_ragged_or_unidentified_rates_fail() {
    let d = design();
    let y = [ZERO; 5];
    let a = audit(&d, y, BOXES).unwrap();
    let mut other = d;
    other.sample_ticks = [0, 2, 4, 6, 8];
    other.step_s = [1, 2];
    assert_eq!(audit(&other, y, BOXES).unwrap(), a);
    let mut bad = other.clone();
    bad.sample_ticks[3] = 7;
    assert!(audit(&bad, y, BOXES).is_err());
    bad = other.clone();
    bad.sample_ticks.reverse();
    assert!(audit(&bad, y, BOXES).is_err());
    bad = other.clone();
    bad.pole_ratios[1] = [2, 8];
    assert!(audit(&bad, y, BOXES).is_err());
    let mut errors = BOXES;
    errors[4] = [[2, 1], [1, 1]];
    assert!(audit(&other, y, errors).is_err());
}
