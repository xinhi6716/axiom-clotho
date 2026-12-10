use clotho_core::iv_fifth_c2::{forecast, timing_hold, Fraction, Outcome, Timing};
fn d() -> Timing {
    Timing {
        registered_s: [-1, 1],
        acquired_s: [[0, 1], [1, 1], [2, 1], [3, 1]],
        received_s: [[1, 10], [11, 10], [21, 10], [31, 10]],
        issue_s: [7, 2],
        target_s: [4, 1],
    }
}
fn run(y: [Fraction; 4], m: Fraction) -> Outcome {
    forecast(&d(), [1, 2], m, y).unwrap()
}
fn cf(v: &(bool, Vec<String>)) -> (i128, i128) {
    let (mut a, mut b) = (1i128, 0i128);
    for s in v.1.iter().rev() {
        let k = i128::from_str_radix(s, 2).unwrap();
        (a, b) = (k * a + b, a);
    }
    (if v.0 { -a } else { a }, b)
}
#[test]
fn upper_lower_and_independent_use_a_single_prefix() {
    let Outcome::Issued(p)=run([[0,1],[0,1],[0,1],[1,1]],[1,1])else{panic!("no forecast")};
    let Outcome::Issued(m)=run([[0,1],[0,1],[0,1],[-1,1]],[1,1])else{panic!("no forecast")};
    assert!(!p.endpoints_attained);
    for q in p.upper_endpoint_cf.iter() {
        assert_eq!(cf(q), (29, 9));
    }
    for q in m.lower_endpoint_cf.iter() {
        assert_eq!(cf(q), (-29, 9));
    }
    for q in p.upper_dual_compact_cf.unwrap().iter() {
        assert_eq!(cf(q), (2, 5));
    }
    assert_eq!(cf(&p.independent_cf[1]), (11, 3));
    assert_eq!(cf(&p.normalized_prefix_cf.unwrap()), (1, 1));
}
#[test]
fn zero_cap_and_exact_prefix_boundary() {
    let Outcome::Issued(p)=run([[8,1],[4,1],[2,1],[1,1]],[0,1])else{panic!("no forecast")};
    assert!(p.endpoints_attained);
    assert_eq!(p.upper_dual_compact_cf, None);
    assert_eq!(cf(&p.upper_endpoint_cf[1]), (1, 2));
    for (last, m) in [([7, 6], [1, 1]), ([-7, 6], [1, 1]), ([1, 100], [0, 1])] {
        assert_eq!(
            run([[0, 1], [0, 1], [0, 1], last], m),
            Outcome::Hold("prefix_excludes_declared_fixture")
        );
    }
}
#[test]
fn add_an_affine_plus_exponential_gauge_and_rescale_curvature() {
    // y_j = (j-2)+8*(1/2)^j + 2 * (0,0,0,1)_j. At j=4 the gauge is 5/2.
    let Outcome::Issued(p)=run([[6,1],[3,1],[2,1],[4,1]],[2,1]) else{panic!("no forecast")};
    assert_eq!(cf(&p.upper_endpoint_cf[1]), (161, 18));
    assert_eq!(cf(&p.normalized_prefix_cf.unwrap()), (1, 1));
}
#[test]
fn strict_freeze_and_external_metadata() {
    let mut c = d();
    c.received_s[1] = c.issue_s;
    assert!(timing_hold(&c).unwrap().is_some());
    let mut c = d();
    c.target_s = c.issue_s;
    assert!(timing_hold(&c).unwrap().is_some());
    let mut c = d();
    c.registered_s = c.acquired_s[0];
    assert!(timing_hold(&c).unwrap().is_some());
    let mut c = d();
    c.acquired_s[2] = [201, 100];
    assert!(timing_hold(&c).unwrap().is_some());
    let mut c = d();
    c.received_s[0] = c.acquired_s[0];
    assert!(timing_hold(&c).unwrap().is_some());
    assert!(matches!(
        forecast(&d(), [2, 3], [1, 1], [[1, 1]; 4]),
        Ok(Outcome::Hold(_))
    ));
    assert!(forecast(&d(), [2, 0], [1, 1], [[1, 1]; 4]).is_err());
    assert!(forecast(&d(), [1, 2], [-1, 1], [[1, 1]; 4]).is_err());
}
