//! Synthetic forward replay, not a fit to a measured device. No seventh-mask
//! response, tree label or wiring diagram is given to either six-input predictor.
//! The forward oracle is small-integer Kirchhoff current balance; it does not
//! call the library's impedance reconstruction or algebraic-field arithmetic.
use clotho_core::iv_reciprocal_three_port::{
    forecast_reciprocal_three_port, ReciprocalStatus,
};
use clotho_core::iv_shared_lead_forest_anchor::{
    forecast_anchored_trunks, AnchorOrientation,
};
use clotho_core::iv_shared_lead_forest_fixed::forecast_fixed_trunk;
use clotho_core::iv_shared_lead_forest_slab::forecast_forest_slabs;
use clotho_core::iv_shared_lead_tree_audit::{audit_three_leaf_tree, ThreeLeafAuditStatus};
use std::cmp::Ordering;

const PAIRS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
type DisplayBand = [Option<f64>; 2];

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b > 0 {
        (a, b) = (b, a % b);
    }
    a
}

struct Network {
    ground: [u64; 3],
    edge: [[u64; 3]; 3],
    diagonal: [u64; 3],
}

impl Network {
    fn new(ground: [u64; 3], links: [u64; 3]) -> Self {
        let mut edge = [[0; 3]; 3];
        for ([i, j], g) in PAIRS.into_iter().zip(links) {
            edge[i][j] = g;
            edge[j][i] = g;
        }
        let diagonal = std::array::from_fn(|i| ground[i] + edge[i].iter().sum::<u64>());
        Self {
            ground,
            edge,
            diagonal,
        }
    }

    /// Selected terminals are clamped to one volt; unselected terminals
    /// draw zero external current, *not* zero volts. Total selected current
    /// equals total current through the three ground shunts (KCL).
    fn read(&self, mask: u8) -> (u64, u64) {
        let selected = |i: usize| mask & (1 << i) != 0;
        let mut voltage_num = [0; 3];
        let mut den = 1;
        match mask.count_ones() {
            1 => {
                let i = (0..3).find(|&n| selected(n)).unwrap();
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                let link = self.edge[j][k];
                den = self.diagonal[j] * self.diagonal[k] - link * link;
                voltage_num[j] = self.edge[j][i] * self.diagonal[k] + link * self.edge[k][i];
                voltage_num[k] = self.edge[k][i] * self.diagonal[j] + link * self.edge[j][i];
            }
            2 => {
                let k = (0..3).find(|&n| !selected(n)).unwrap();
                den = self.diagonal[k];
                voltage_num[k] = self.edge[k].iter().sum();
            }
            3 => {}
            _ => panic!("expected a nonempty three-terminal mask"),
        }
        for (i, num) in voltage_num.iter_mut().enumerate() {
            if selected(i) {
                *num = den;
            }
        }
        // Check both the unselected nodal equations and independent current
        // sums; a swapped edge or grounded (instead of floating) unused pin
        // should fail here before it can masquerade as a predictor failure.
        let mut from_pins = 0;
        for i in 0..3 {
            let leaving = self.diagonal[i] * voltage_num[i];
            let incoming: u64 = (0..3).map(|j| self.edge[i][j] * voltage_num[j]).sum();
            if selected(i) {
                from_pins += leaving - incoming;
            } else {
                assert_eq!(leaving, incoming);
            }
        }
        let to_ground: u64 = (0..3).map(|i| self.ground[i] * voltage_num[i]).sum();
        assert_eq!(from_pins, to_ground);
        let div = gcd(to_ground, den);
        (to_ground / div, den / div)
    }

    // Choose one conductance scale using ONLY the six calibration
    // denominators. The scaled network has exactly representable inputs,
    // without independently perturbing the measurements to nearest floats.
    fn calibration(&self) -> ([f64; 3], [f64; 3], u64) {
        let six = [1, 2, 4, 3, 5, 6].map(|mask| self.read(mask));
        let scale = six
            .iter()
            .fold(1, |acc, &(_, d)| acc / gcd(acc, d) * d);
        let six = six.map(|q| scaled(q, scale));
        ([six[0], six[1], six[2]], [six[3], six[4], six[5]], scale)
    }

    // Inverse-Y off-diagonal cofactors, without their shared positive
    // denominator. A boundary admits a positive-leaf resistance tree if
    // at least two of these three are tied at the minimum.
    fn tree_minimum_count(&self) -> usize {
        let cofactor = PAIRS.map(|[i, j]| {
            let k = 3 - i - j;
            self.edge[i][j] * self.diagonal[k] + self.edge[i][k] * self.edge[j][k]
        });
        let least = *cofactor.iter().min().unwrap();
        cofactor.iter().filter(|&&x| x == least).count()
    }
}

fn scaled((num, den): (u64, u64), scale: u64) -> f64 {
    assert_eq!(scale % den, 0);
    let n = num * (scale / den);
    assert!(n < (1 << 53));
    n as f64
}

#[derive(Debug, Default, PartialEq)]
struct Tally {
    scored: usize,
    tree_point: usize,
    tree_abstention: usize,
    physical_triangles: usize,
    triangle_with_tree_signature: usize,
}

fn score(ground: [u64; 3], links: [u64; 3], tally: &mut Tally) {
    let network = Network::new(ground, links);
    let (singles, pairs, scale) = network.calibration();
    let reciprocal = forecast_reciprocal_three_port(singles, pairs).unwrap();
    let tree = audit_three_leaf_tree(singles, pairs).unwrap();
    // Only after *both* fits do we evaluate the separate all-on read.
    let abc = scaled(network.read(7), scale);
    let tag = (ground, links);
    assert_eq!(reciprocal.status, ReciprocalStatus::Projected, "{tag:?}");
    assert_eq!(reciprocal.triple_s, Some([Some(abc); 2]), "{tag:?}");
    let ties = network.tree_minimum_count();
    let compatible = ties >= 2;
    assert_eq!(
        reciprocal.effective_tree_compatible,
        Some(compatible),
        "{tag:?}"
    );
    let expected_status = match ties {
        1 => ThreeLeafAuditStatus::IncompatibleRoots,
        2 => ThreeLeafAuditStatus::NestedCompatible,
        3 => ThreeLeafAuditStatus::StarCompatible,
        _ => unreachable!(),
    };
    assert_eq!(tree.status, expected_status, "{tag:?}");
    assert_eq!(tree.triple_s, compatible.then_some([Some(abc); 2]), "{tag:?}");
    tally.scored += 1;
    tally.tree_point += usize::from(compatible);
    tally.tree_abstention += usize::from(!compatible);
    let triangle = links.iter().all(|&y| y > 0);
    tally.physical_triangles += usize::from(triangle);
    tally.triangle_with_tree_signature += usize::from(triangle && compatible);
}

#[test]
fn six_calibration_masks_predict_separate_seventh_mask_on_4096_networks() {
    let mut t = Tally::default();
    // Four possibilities per shunt (1..4) and link (0..3), including
    // disconnected, chain, and fully coupled three-terminal networks.
    for code in 0..4096usize {
        let digit = |i: usize| ((code >> (2 * i)) & 3) as u64;
        let shunts = std::array::from_fn(|i| 1 + digit(i));
        let links = std::array::from_fn(|i| digit(i + 3));
        score(shunts, links, &mut t);
    }
    assert_eq!(
        t,
        Tally {
            scored: 4096,
            tree_point: 1006,
            tree_abstention: 3090,
            physical_triangles: 1728,
            triangle_with_tree_signature: 366,
        }
    );
}

#[test]
fn a_physical_triangle_and_a_different_star_share_the_entire_boundary_packet() {
    // Physical circuit: triangle links and three ground shunts, all 3 S
    // after calibration-only scaling. The alternative circuit is a star:
    // 1/12 ohm common trunk, 1/12 ohm per private leaf, NO interleaf links.
    // For this latter circuit, G(k)=12k/(k+1) for k selected terminals.
    let triangle = Network::new([1; 3], [1; 3]);
    let (s, p, scale) = triangle.calibration();
    assert_eq!((s, p, scale), ([6.; 3], [8.; 3], 3));
    let star = |n: u64| 12 * n / (n + 1);
    for mask in 1u8..=7 {
        assert_eq!(
            scaled(triangle.read(mask), scale),
            star(mask.count_ones().into()) as f64
        );
    }
    let forecast = forecast_reciprocal_three_port(s, p).unwrap();
    assert_eq!(forecast.effective_tree_compatible, Some(true));
    assert_eq!(forecast.triple_s, Some([Some(9.); 2]));
}

fn point(x: f64) -> [f64; 2] {
    [x; 2]
}

// Exact small positive dyadics used below; no rounding oracle, production
// algebraics, radicals computed in f64, or tolerances in these checks.
fn ratio(x: f64) -> (u128, u128) {
    assert!((0.125..4.).contains(&x));
    let bits = x.to_bits();
    let exp = (bits >> 52) & 2047;
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    (u128::from(mantissa), 1u128 << (1075 - exp))
}

fn check_strict_bracket(band: DisplayBand, cmp: impl Fn(u128, u128) -> Ordering) {
    let [lo, hi] = band.map(Option::unwrap);
    assert_eq!(lo.to_bits() + 1, hi.to_bits(), "not a tight bracket");
    let (a, b) = ratio(lo);
    assert_eq!(cmp(a, b), Ordering::Less);
    let (a, b) = ratio(hi);
    assert_eq!(cmp(a, b), Ordering::Greater);
}

fn rational(band: DisplayBand, n: u128, d: u128) {
    check_strict_bracket(band, |x, y| (x * d).cmp(&(y * n)));
}

#[test]
fn matched_nondyadic_star_supplies_an_algebraic_witness_not_a_rounded_point() {
    let s = [point(1.); 3];
    let p = [Some(point(1.5)); 3];
    let domain = [0., 0.5];
    let before = forecast_forest_slabs(s, p, domain, 5, 63).unwrap();
    let after = forecast_anchored_trunks(s, p, domain).unwrap();
    for (old, new) in before.orientations.iter().zip(&after) {
        assert!(old.outer_s.is_some() && old.witness_trunk_ohm.is_none());
        let AnchorOrientation::Projected {
            trunk_ohm, triple_s, star_compatible, ..
        } = new else {
            panic!("same packet has an exact attainable star");
        };
        assert!(*star_compatible);
        rational(*trunk_ohm, 1, 3);
        rational(triple_s.lower_s, 9, 5);
        assert_eq!(triple_s.lower_s, triple_s.upper_s);
        assert!(triple_s.lower_attained && triple_s.upper_attained);
        for neighbor in triple_s.lower_s.map(Option::unwrap) {
            assert!(!triple_s.contains(neighbor));
        }
    }
}

#[test]
fn matched_irrational_anchor_recovers_an_open_lower_edge_and_attained_star_upper() {
    let s = [point(1.), point(1.), point(2.)];
    let p = [None, Some(point(2.5)), Some(point(2.5))];
    let domain = [0., 0.5];
    let old = forecast_forest_slabs(s, p, domain, 5, 63).unwrap();
    let new = forecast_anchored_trunks(s, p, domain).unwrap();
    for (i, (o, a)) in old.orientations.iter().zip(&new).enumerate() {
        assert!(o.outer_s.is_some() && o.witness_trunk_ohm.is_none());
        let AnchorOrientation::Projected {
            anchor_pair, trunk_ohm, triple_s, star_compatible,
        } = a else {
            panic!("orientation {i} has a usable exact cross anchor");
        };
        assert_ne!(*anchor_pair, i);
        assert!(*star_compatible);
        // r=(4-sqrt(6))/10. The sign check uses the physically smaller root.
        check_strict_bracket(*trunk_ohm, |x, y| {
            assert!(4 * y > 10 * x);
            (6 * y * y).cmp(&(4 * y - 10 * x).pow(2))
        });
        // Star ABC is sqrt(24)-2 S, NOT the rounded square root.
        check_strict_bracket(triple_s.upper_s, |x, y| {
            (x + 2 * y).pow(2).cmp(&(24 * y * y))
        });
        assert!(triple_s.upper_attained);
        if i == 0 {
            // A and B may share an unknown nonzero additional path. Their
            // private paths must stay positive; the collapsed limit is open.
            assert_eq!(triple_s.lower_s, [Some(2.5); 2]);
            assert!(!triple_s.lower_attained);
            assert!(!triple_s.contains(2.5));
            assert!(triple_s.contains(2.75));
            let [lo, hi] = triple_s.upper_s.map(Option::unwrap);
            assert!(triple_s.contains(lo) && !triple_s.contains(hi));
        } else {
            assert_eq!(triple_s.lower_s, triple_s.upper_s);
            assert!(triple_s.lower_attained);
        }
    }
}

#[test]
fn a_point_on_the_nested_pair_is_not_a_trunk_anchor_for_that_orientation() {
    let s = [point(1.); 3];
    let p = [Some(point(1.5)), Some([1.25, 1.75]), Some([1.25, 1.75])];
    let anchored = forecast_anchored_trunks(s, p, [0., 0.5]).unwrap();
    assert!(matches!(&anchored[0], AnchorOrientation::Unresolved));
    for a in &anchored[1..] {
        let AnchorOrientation::Projected {
            anchor_pair, trunk_ohm, triple_s, ..
        } = a else {
            panic!("AB is an exact cross pair for this orientation");
        };
        assert_eq!(*anchor_pair, 0);
        rational(*trunk_ohm, 1, 3);
        // These designations allow a deeper unmeasured-in-detail AC or BC,
        // but their attained star upper endpoint is always 9/5 S.
        rational(triple_s.upper_s, 9, 5);
    }
    // For exactly the same boxes a DIFFERENT trunk (1/4) has a valid
    // AB-nested completion: cross pairs 8/5 S, held triple 56/29 S.
    // Therefore the foregoing 1/3 anchor does not apply to AB-nested.
    let fixed = forecast_fixed_trunk(s, p, 0.25).unwrap();
    let support = fixed.orientations[0].as_ref().unwrap();
    rational(support.lower_s, 56, 29);
    assert_eq!(support.lower_s, support.upper_s);
    assert!(support.lower_attained && support.upper_attained);
}

#[test]
fn unresolved_boxes_do_not_certify_infeasibility() {
    let s = [point(1.); 3];
    let p = [Some([1.25, 1.75]); 3];
    let a = forecast_anchored_trunks(s, p, [0., 0.5]).unwrap();
    assert!(a.iter().all(|v| matches!(v, AnchorOrientation::Unresolved)));
    // A concrete star at 1/4 ohm has all pairs 8/5 S and ABC exactly 2 S.
    let f = forecast_fixed_trunk(s, p, 0.25).unwrap();
    assert!(f.star_compatible);
    assert!(f.orientations.iter().all(|v| v.as_ref().unwrap().contains(2.)));
}
