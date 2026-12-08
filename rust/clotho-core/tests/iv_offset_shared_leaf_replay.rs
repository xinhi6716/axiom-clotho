//! Synthetic, dimensioned arithmetic fixture, not a device validation.
//! Two exact static laws conceal the edge offset on all donor curves. The
//! same offset must accompany every prediction for the fourth rectangle.

use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_inverse_offset_trajectory::{search_inverse_offset_trajectory, OffsetTrajectoryBranch},
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_monotone_inverse::MonotoneSample,
    iv_shared_leaf_curve::{score_shared_leaf_curve, SharedCurveStatus},
    iv_shared_leaf_events::{
        compare_leaf_events, BranchEventQuery, EventCompatibility, LeafBranchEvents, LeafEvents,
        RequestedEvent,
    },
};

const DONORS: [(f64, f64); 3] = [(2.0, 2.0), (1.0, 6.0), (0.75, 22.0)];
const HELD_V: [f64; 4] = [-1.0, -0.25, 0.25, 1.0];
const BRANCH: [&str; 2] = ["negative", "positive"];
const THRESHOLD_A: [f64; 2] = [-1.0 / 16.0, 1.0 / 8.0];

fn rectangle(w: f64, h: f64) -> EffectiveGeometry {
    EffectiveGeometry {
        area_um2: [w * h; 2],
        perimeter_um: [2.0 * (w + h); 2],
    }
}

// Disjoint source windows: 312 negative observations and 315 nonnegative.
// All source voltages/currents and geometries are exactly represented dyadics.
fn training(negative: bool) -> Vec<InverseSeriesTrace> {
    DONORS.iter().enumerate().map(|(k, &(w, h))| {
        let a = w * h;
        InverseSeriesTrace {
            id: format!("donor-{k}"),
            geometry: rectangle(w, h),
            samples: (-104..=104).filter(|&n| (n < 0) == negative).map(|n| {
                let j = f64::from(n) / 128.0;
                MonotoneSample { current_a: [a * j; 2], voltage_v: [(a + 8.0) * j; 2] }
            }).collect(),
        }
    }).collect()
}

#[test]
fn identical_donors_do_not_identify_the_held_law() {
    // For every donor P=3A-4. Hence B=(w+2d)(h+2d) satisfies
    // B/A=1+3d+4d(d-1)/A. With fixed R=1 and common nonzero density J,
    // V-RI=8J B/A agrees across unequal donor areas iff d is 0 or 1.
    // The corresponding intrinsic inverse laws have slope k=8 and k=32.
    for neg in [true, false] {
        for (trace, (w, h)) in training(neg).iter().zip(DONORS) {
            let a = w * h;
            assert_eq!(2.0 * (w + h), 3.0 * a - 4.0);
            for (delta, k) in [(0.0, 8.0), (1.0, 32.0)] {
                let effective_a = (w + 2.0 * delta) * (h + 2.0 * delta);
                for s in &trace.samples {
                    let (i, v) = (s.current_a[0], s.voltage_v[0]);
                    // Cross-multiplied, entirely dyadic: no equality tolerance.
                    assert_eq!((v - i) * effective_a, k * i);
                }
            }
        }
    }
    // Fourth geometry 0.5 x 0.5: V/I = 33 or 153/25 ohms, respectively.
    assert_eq!((33.0 - 1.0) * 0.25, 8.0);
    assert_eq!((153.0 - 25.0) * 6.25, 32.0 * 25.0);
}

#[test]
fn same_offset_rejects_mixed_curves_and_joint_events_even_when_marginals_pass() {
    let sources = [training(true), training(false)];
    let density: [Vec<f64>; 2] = [-1.0, 1.0].map(|sign| {
        (1..=40).map(|n| sign * f64::from(n) / 256.0).collect()
    });
    let query = HELD_V.map(|v| [v; 2]);
    let branches: [_; 2] = std::array::from_fn(|b| OffsetTrajectoryBranch {
        id: BRANCH[b], traces: &sources[b], densities: &density[b],
        query_v: &query[2 * b..2 * b + 2], threshold_a: THRESHOLD_A[b],
    });
    // Search is continuous across [0,1], not a hand-supplied two-point prior.
    // Held currents are not an input. The two truths are constructed only
    // below, after freezing the result for the registered voltage windows.
    let pred = search_inverse_offset_trajectory(&branches, rectangle(0.5, 0.5),
        InverseOffsetConfig {
            delta_um: [0.0, 1.0], rs_ohm: [1.0, 1.0], max_depth: 5, max_leaves: 32,
        },
    ).unwrap();
    let boxes: Vec<_> = pred.leaves.iter().map(|l| {
        (l.cell, l.branches.iter().flat_map(|b| b.current_a.iter().copied()).collect())
    }).collect();
    let mut monotone = 0;
    for mask in 0..16 {
        let truth: [f64; 4] = std::array::from_fn(|i| {
            if mask & (1 << i) == 0 { HELD_V[i] / 33.0 } else { 25.0 * HELD_V[i] / 153.0 }
        });
        monotone += usize::from(truth.windows(2).all(|w| w[0] <= w[1]));
        let s = score_shared_leaf_curve(&boxes, &truth.map(|i| Some([i; 2]))).unwrap();
        assert_eq!(s.pointwise_intersects, [Some(true); 4], "mask {mask}");
        if mask == 0 || mask == 15 {
            assert_eq!(s.status, SharedCurveStatus::CommonLeafNotExcluded);
            let true_delta = if mask == 0 { 0.0 } else { 1.0 };
            assert!(s.common_cells.iter().any(|&id| {
                let [lo, hi] = pred.cells[id].delta_um;
                lo <= true_delta && true_delta <= hi
            }));
        } else {
            assert_eq!(s.status, SharedCurveStatus::CrossLeafOnly, "mixed mask {mask}");
        }
    }
    // Simple monotonicity would still accept seven of the fourteen impostors.
    assert_eq!(monotone, 9);

    let events: Vec<_> = pred.leaves.iter().map(|leaf| LeafEvents {
        leaf: leaf.cell,
        branches: leaf.branches.iter().enumerate().map(|(b, p)| LeafBranchEvents {
            branch: BRANCH[b].into(),
            indices: p.event.candidate_ordinals.clone(),
            no_hit: p.event.no_hit_possible,
        }).collect(),
    }).collect();
    let score = |desired: [RequestedEvent; 2]| {
        let plan: [_; 2] = std::array::from_fn(|b| BranchEventQuery {
            branch: BRANCH[b].into(), knots: 2, requested: Some(desired[b]),
        });
        compare_leaf_events(&plan, &events).unwrap()
    };
    use RequestedEvent::{Hit, NoHit};
    for observed in [[Hit(0), NoHit], [Hit(1), Hit(1)]] {
        // The complete signed linear law actually realizes these outcomes.
        assert_eq!(score(observed).status, EventCompatibility::NotExcluded);
    }
    // Negative early at -1 V requires the low-current world; a positive hit
    // on this roster requires the high-current world. Each branch separately
    // admits the requested outcome, but no common leaf admits the combination.
    let mixed = score([Hit(0), Hit(1)]);
    assert_eq!(mixed.pointwise, [Some(true); 2]);
    assert_eq!(mixed.status, EventCompatibility::ExcludedByJoint);
    assert!(mixed.matching_leaves.is_empty());
}
