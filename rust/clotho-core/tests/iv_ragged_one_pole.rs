use clotho_core::iv_ragged_one_pole::{audit, Audit, Design, Fraction};
use clotho_core::iv_short_clock_moments::Exact;
const O: Fraction = [0, 1];
const E0: [[Fraction; 2]; 4] = [[O; 2]; 4];
// Independent Euclidean continued-fraction encoder for these small fixed expected values.
fn f(x: i64, y: i64) -> Exact {
    let (mut a, mut b) = (x.unsigned_abs(), y as u64);
    let mut terms = vec![];
    while b != 0 {
        terms.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    (x < 0, terms)
}
fn d() -> Design {
    Design {
        sample_ticks: [0, 1, 3, 4],
        step_s: [1, 1],
        pole_ratio: [1, 2],
        curvature_cap: [1, 1],
    }
}
fn end(d: &Design, v: Fraction, e: [[Fraction; 2]; 4]) -> Audit {
    audit(d, [O, O, O, v], e).unwrap()
}

#[test]
fn same_reports_two_tents_pass_but_one_common_path_fails() {
    let a = end(&d(), [2, 1], E0);
    assert_eq!(a.weights_cf, [f(-2, 5), f(11, 10), f(-17, 10), f(1, 1)]);
    assert_eq!(a.hinge_root_s_cf, f(11, 7));
    assert_eq!(a.curvature_radius_cf, f(107, 70));
    assert_eq!(a.independent_radius_cf, f(21, 10));
    assert!(a.independent_compatible && !a.compatible && !a.endpoints_attained);
    for sign in [-1, 1] {
        assert!(!end(&d(), [sign * 107, 70], E0).compatible);
        assert!(end(&d(), [sign * 106, 70], E0).compatible);
        assert!(end(&d(), [sign * 21, 10], E0).independent_compatible);
        assert!(!end(&d(), [sign * 22, 10], E0).independent_compatible);
    }
}
#[test]
fn hard_errors_are_signed_and_contracted_once_for_all_appearances() {
    // e0∈[1,2], e1∈[-1,0], e2∈[-2,-1], e3=1/2, so Σw e∈[3/10,7/2].
    let e = [
        [[1, 1], [2, 1]],
        [[-1, 1], O],
        [[-2, 1], [-1, 1]],
        [[1, 2]; 2],
    ];
    let mut d = d();
    d.curvature_cap = O;
    let a = end(&d, [3, 10], e);
    assert_eq!(a.error_band_cf, [f(3, 10), f(7, 2)]);
    assert_eq!(a.corrected_contrast_cf, [f(-16, 5), f(0, 1)]);
    assert_eq!(a.support_cf, a.error_band_cf);
    assert!(a.compatible && a.endpoints_attained);
    assert!(end(&d, [7, 2], e).compatible);
    assert!(!end(&d, [29, 100], e).compatible);
    d.curvature_cap = [1, 1];
    assert!(!end(&d, [176, 35], e).compatible); // 7/2+107/70, closure only.
    assert!(end(&d, [5, 1], e).compatible);
}
#[test]
fn annihilates_known_signed_pole_and_affine_for_all_registered_reports() {
    for ticks in [
        [0, 1, 2, 3],
        [0, 1, 4, 7],
        [23, 25, 29, 30],
        [u32::MAX - 7, u32::MAX - 5, u32::MAX - 1, u32::MAX],
    ] {
        let mut d = d();
        d.curvature_cap = O;
        d.sample_ticks = ticks;
        d.step_s = [2, 3];
        let y = ticks.map(|k| {
            let j = k - ticks[0];
            let den = 1_i64 << j;
            [(9 - 2 * i64::from(j)) * den - 7, den]
        });
        assert!(audit(&d, y, E0).unwrap().compatible);
        let mut shift = y;
        shift[3][0] += 1;
        assert!(!audit(&d, shift, E0).unwrap().compatible);
    }
}
#[test]
fn time_translation_witness_scaling_and_rate_misspecification() {
    let mut d = d();
    let a = end(&d, O, E0);
    d.sample_ticks = [200, 201, 203, 204];
    assert_eq!(a, end(&d, O, E0));
    d.step_s = [2, 1];
    let b = end(&d, O, E0);
    assert_eq!(a.weights_cf, b.weights_cf);
    assert_eq!(b.hinge_root_s_cf, f(22, 7));
    assert_eq!(b.curvature_radius_cf, f(214, 35));
    d.curvature_cap = O;
    let y = [[1, 1], [1, 2], [1, 8], [1, 16]];
    assert!(audit(&d, y, E0).unwrap().compatible);
    d.pole_ratio = [2, 3];
    assert!(!audit(&d, y, E0).unwrap().compatible);
}
#[test]
fn exact_curved_path_and_replicated_polynomial_controls() {
    let mut d = d();
    d.step_s = [1, 2];
    // y=t²/2 satisfies the cap 1 exactly on the entire interval.
    let y = d.sample_ticks.map(|k| [i64::from(k * k), 8]);
    assert!(audit(&d, y, E0).unwrap().compatible);
    d.sample_ticks = [0, 1, 2, 3];
    d.step_s = [1, 1];
    let a = end(&d, O, E0);
    assert_eq!(a.weights_cf, [f(-1, 2), f(2, 1), f(-5, 2), f(1, 1)]);
    assert_eq!(a.curvature_radius_cf, f(7, 6));
    assert_eq!(a.independent_radius_cf, f(3, 2));
}
#[test]
fn fourth_report_support_does_not_depend_on_the_fourth_value() {
    let mut d = d();
    d.curvature_cap = O;
    let y = [O, [2, 1], O, [11, 1]];
    let a = audit(&d, y, E0).unwrap();
    assert_eq!(a.fourth_given_first_three_cf, [f(-11, 5), f(-11, 5)]);
    assert!(!a.compatible);
    let mut b = y;
    b[3] = [-11, 5];
    let v = audit(&d, b, E0).unwrap();
    assert_eq!(a.fourth_given_first_three_cf, v.fourth_given_first_three_cf);
    assert!(v.compatible);
}
#[test]
fn rejects_unregistered_inputs_without_panics() {
    for ticks in [[0, 1, 1, 4], [1, 0, 2, 4], [0, 1, 2, 65]] {
        let mut d = d();
        d.sample_ticks = ticks;
        assert!(audit(&d, [O; 4], E0).is_err());
    }
    for bad in [O, [1, 1], [-1, 2], [2, 1], [1, 0], [1, -1]] {
        let mut d = d();
        d.pole_ratio = bad;
        assert!(audit(&d, [O; 4], E0).is_err());
    }
    let mut d = d();
    d.curvature_cap = [-1, 1];
    assert!(audit(&d, [O; 4], E0).is_err());
    d.curvature_cap = O;
    d.step_s = O;
    assert!(audit(&d, [O; 4], E0).is_err());
    d.step_s = [1, 1];
    let mut e = E0;
    e[2] = [[1, 1], O];
    assert!(audit(&d, [O; 4], e).is_err());
    d.sample_ticks = [0, 1, 2, 64];
    d.pole_ratio = [1, 65537];
    assert!(audit(&d, [O; 4], E0).is_err());
    d.pole_ratio = [5_000_000, 10_000_000];
    assert!(audit(&d, [O; 4], E0).is_ok());
}
