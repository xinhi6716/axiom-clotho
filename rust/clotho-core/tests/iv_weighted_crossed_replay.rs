//! Synthetic terminal-current prediction, not a device or instrument test.
//! Three training geometries fit two different area/perimeter laws. Freeze
//! both target forecasts and the independently declared route/bias boxes
//! before measuring either coupon; use the held target only for final scoring.
use clotho_core::{
    iv_crossover_target_plan::CrossoverTargetCell,
    iv_crossover_voltage_admission::{
        admit_crossover_voltage, DeliveredVoltageRead, RegisteredVoltageRead, VoltagePlaneStatus,
        VoltageWindowRelation,
    },
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_abba_observation::{reduce_abba_observation, AbbaStatus},
    iv_offset_coupon_condition::{condition_offset_coupon, CouponCondition, CouponConditionStatus},
    iv_port_crossover::PortCouponBand,
    iv_port_triplet_drift::{reduce_port_triplets, PortTripletStatus},
    iv_timed_crossover_plan::{build_timed_crossover_plan, TimedCrossoverPlan},
    iv_weighted_port_crossover::{weighted_port_observation, WeightedSchedule},
};

type Geometry = (i64, i64); // area, perimeter
const ACTIVE: Geometry = (16, 16);
const REFERENCE: Geometry = (16, 28);
const TARGET: Geometry = (36, 24);
const FOUR: [f64; 4] = [0., 1., 4., 6.]; // A1, B1, B2, A2
const SIX: [i64; 6] = [0, 1, 3, 4, 6, 9]; // insert A1 at 3, B2 at 9
const N: usize = 8; // two independent lead axes, each partitioned into eight
const V_MV: [f64; 2] = [99.75, 100.25];
const GAIN: [f64; 2] = [63. / 64., 65. / 64.];
const ETA_UA: f64 = 0.6; // hard error per read, not per contrast
const ZERO: CurrentBound = [Some(0.); 2];

#[derive(Clone, Copy)]
struct World { delta: i64, k: i64 }
fn area((a, p): Geometry, delta: i64) -> i64 { a + p * delta + 4 * delta * delta }
impl World {
    fn z(self, g: Geometry) -> f64 {
        let e = area(g, self.delta);
        (e + self.k) as f64 / e as f64 // kΩ, including 1 kΩ background
    }
}
fn train() -> [World; 2] {
    // On these donor geometries P=2A−4, so E(delta=1)=3E(delta=0).
    // Input tuples are (geometry, calibration current in µA, bias in mV).
    let donors = [((9,14),9,99), ((16,28),16,106), ((25,46),25,115)];
    [0, 1].map(|delta| {
        let ks = donors.map(|(g, i, v)| {
            let n = (v - i) * area(g, delta);
            assert_eq!(n % i, 0);
            n / i
        });
        assert_eq!(ks, [ks[0]; 3]);
        World { delta, k: ks[0] }
    })
}

// These are deliberately loose *synthetic* current intervals: < 200 µA
// magnitudes and a handful of binary64 operations per bound, padded by
// 10^-9 µA before unit conversion. Not a claim about metrology precision.
fn amps(lo_ua: f64, hi_ua: f64) -> [f64; 2] {
    [(lo_ua - 1e-9) / 1e6, (hi_ua + 1e-9) / 1e6]
}
fn finite(b: CurrentBound) -> [f64; 2] { b.map(Option::unwrap) }
fn cell(id: usize, m: World, leads: [[f64;2];2], gain: [f64;2], mv:[f64;2]) -> CrossoverTargetCell {
    let forecast = |g, l: [f64;2], v: [f64;2]| {
        amps(v[0]/(m.z(g)+l[1]), v[1]/(m.z(g)+l[0])).map(Some)
    };
    CrossoverTargetCell {
        cell: id,
        ports: leads.map(|l| PortCouponBand {
            active_a: forecast(ACTIVE,l,mv), reference_a: forecast(REFERENCE,l,mv), gain,
        }),
        // Distinct held geometry, no fixture lead and 100 mV target query.
        target_a: vec![forecast(TARGET,[0.;2],[100.;2])],
    }
}
fn frozen(weight: Option<&WeightedSchedule>) -> TimedCrossoverPlan {
    let l = |i| [i as f64/(2*N) as f64, (i+1) as f64/(2*N) as f64];
    let mut cells = Vec::new();
    for (w, m) in train().into_iter().enumerate() {
        for p in 0..N { for q in 0..N {
            cells.push(cell((w*N+p)*N+q,m,[l(p),l(q)],GAIN,V_MV));
        }}
    }
    build_timed_crossover_plan(&cells,1,0,ZERO,2.*ETA_UA/1e6,weight).unwrap()
}
fn condition(plan: &TimedCrossoverPlan, q: Option<CurrentBound>) -> CouponCondition {
    condition_offset_coupon(&plan.leaves, &[q.map(finite)], 1).unwrap()
}
fn retains_only(post: &CouponCondition, world: usize) {
    assert_eq!(post.status, CouponConditionStatus::RetainedFinite);
    assert!(!post.surviving_cells.is_empty());
    assert!(post.surviving_cells.iter().all(|id| *id / (N*N) == world));
    assert_eq!(post.target[0].union_a.len(), 1);
}
fn raw_four(
    m: World, leads: [f64;2], gain: [f64;2], slope: f64,
    mv: [f64;4], error: [f64;4], eta: f64,
) -> [[f64;2];4] {
    // Unknown port offsets may differ; this particular fixture shares its
    // time slope. Stable positive gain multiplies the terminal current only.
    std::array::from_fn(|i| {
        let p = i/2;
        let g = if i==0 || i==3 { ACTIVE } else { REFERENCE };
        let x = gain[p]*mv[i]/(m.z(g)+leads[p]) + [-3.,5.][p] + slope*FOUR[i] + error[i];
        assert!(error[i].abs() <= eta);
        amps(x-eta, x+eta)
    })
}

#[test]
fn frozen_unequal_time_plan_separates_targets_over_voltage_gain_lead_and_read_error_boxes() {
    let weights = WeightedSchedule::new(FOUR).unwrap();
    let plan = frozen(Some(&weights));
    assert_eq!(plan.prior.target[0].union_a.len(), 2);
    let w0_min = plan.leaves[..N*N].iter().map(|c| finite(c.coupon_a[0])[0]).fold(f64::INFINITY,f64::min);
    let w1_max = plan.leaves[N*N..].iter().map(|c| finite(c.coupon_a[0])[1]).fold(f64::NEG_INFINITY,f64::max);
    // Positive weights add to one; signed read weights have L1 norm two.
    // Two expanded world boxes cannot touch when 4 * per-read η < gap.
    let eta_limit = (w0_min-w1_max)*1e6/4.;
    assert!((eta_limit-0.630040867).abs() < 1e-7 && ETA_UA < eta_limit);
    let [lo,hi] = plan.design.ranked[0].worst_target_a.unwrap();
    assert!((hi-lo)*1e6 < 1e-7); // design-level worst case: one target band
    let held = [200./7.,3200./167.].map(|ua| ua/1e6); // evaluation only
    for (w,m) in train().into_iter().enumerate() {
        for (leads,gain) in [
            ([0.,0.],[GAIN[1];2]), ([0.5,0.5],[GAIN[0];2]),
            ([0.,0.5],GAIN), ([0.5,0.],[GAIN[1],GAIN[0]]),
        ] {
            let idx = |l: f64| if l==0. {0} else {N-1};
            let id = (w*N+idx(leads[0]))*N+idx(leads[1]);
            // All 16 delivered-voltage sign corners crossed with all 16
            // independent raw error sign corners, not the same sign mask.
            for v in 0..16 { for e in 0..16 {
                let mv = std::array::from_fn(|i| V_MV[(v >> i) & 1]);
                let eps = std::array::from_fn(|i| [-ETA_UA,ETA_UA][(e >> i) & 1]);
                let raw = raw_four(m,leads,gain,-6.25,mv,eps,ETA_UA);
                let q = weighted_port_observation(&weights,raw).unwrap();
                let post = condition(&plan,Some(q));
                retains_only(&post,w);
                assert!(post.surviving_cells.contains(&id));
                let [lo,hi] = finite(post.target[0].union_a[0]);
                assert!(lo <= held[w] && held[w] <= hi);
            }}
        }
    }
}

#[test]
fn ignoring_unequal_times_can_select_the_wrong_world_and_forward_weights_must_match() {
    let weights = WeightedSchedule::new(FOUR).unwrap();
    let plan = frozen(Some(&weights));
    let [m0,m1] = train();
    let q0 = raw_four(m0,[0.,0.5],[1.;2],-6.25,[100.;4],[0.;4],0.);
    let checked = reduce_abba_observation(FOUR,q0.map(Some)).unwrap();
    assert_eq!(checked.status,AbbaStatus::UnbalancedTimes);
    assert!(checked.contrast_a.is_none());
    retains_only(&condition(&plan,Some(weighted_port_observation(&weights,q0).unwrap())),0);

    // Counterfactual: silently impose fake equal outer gaps. For true world
    // zero, its common slope leaves (h2-h1)*s/2 = −3.125 µA, inside world 1.
    let naive = reduce_abba_observation([0.,1.,4.,5.],q0.map(Some)).unwrap().contrast_a.unwrap();
    let [lo,hi] = finite(naive);
    assert!(lo <= -3.125e-6 && -3.125e-6 <= hi);
    retains_only(&condition(&plan,Some(naive)),1);

    // Both protocols are legal, but they target DIFFERENT port averages.
    // Here external lead calibrations are point values, making the mismatch
    // directly visible: reusing an equal-port prior excludes even the truth.
    let precise: Vec<_> = [m0,m1].into_iter().enumerate().map(|(w,m)|
        cell(w*N*N,m,[[0.;2],[0.5;2]],[1.;2],[100.;2])
    ).collect();
    let build = |s| build_timed_crossover_plan(&precise,1,0,ZERO,0.,s).unwrap();
    let right = build(Some(&weights));
    let wrong = build(None);
    let raw = raw_four(m1,[0.,0.5],[1.;2],-6.25,[100.;4],[0.;4],0.);
    let measured = weighted_port_observation(&weights,raw).unwrap();
    retains_only(&condition(&right,Some(measured)),1);
    assert_eq!(condition(&wrong,Some(measured)).status,CouponConditionStatus::AllContradicted);
}

#[test]
fn two_additional_same_port_visits_break_an_exact_four_raw_read_alias_for_independent_slopes() {
    let weights = WeightedSchedule::new(FOUR).unwrap();
    let four_plan = frozen(Some(&weights));
    let six_plan = frozen(None); // six-read statistic is the equal-port mean
    // Exact rational fixture at +100 mV, no lead, unit gain: B=800/53 µA
    // in both worlds; A=B or A=200/17 µA. An integer grid handles the two
    // possible slopes and all six readbacks without approximate comparisons.
    const SCALE: i64 = 2*53*17; // ticks/µA
    let packets = train().map(|m| {
        let ticks = |g| {
            let a = area(g,m.delta);
            let n = 100*SCALE*a;
            assert_eq!(n%(a+m.k),0);
            n/(a+m.k)
        };
        let (a,b) = (ticks(ACTIVE),ticks(REFERENCE));
        assert_eq!((b-a)%2,0);
        let slope = [a-b,(b-a)/2]; // tick/time
        let offset = [20*SCALE-a,30*SCALE-b-4*slope[1]];
        std::array::from_fn::<_,6,_>(|i| {
            let p = usize::from(i>=3);
            let current = if i==0 || i==2 || i==4 {a} else {b};
            current+offset[p]+slope[p]*SIX[i]
        })
    });
    let to_four = |p: &[i64;6]| [p[0],p[1],p[3],p[4]];
    assert_eq!(to_four(&packets[0]),to_four(&packets[1]));
    assert_eq!(to_four(&packets[0]),[20,20,30,30].map(|x| x*SCALE));
    assert_ne!(packets[0][2],packets[1][2]);
    assert_ne!(packets[0][5],packets[1][5]);
    let to_a = |t: i64| { let x = t as f64/SCALE as f64; amps(x,x) };
    let fake_common = weighted_port_observation(&weights,to_four(&packets[1]).map(to_a)).unwrap();
    // Wrong if independently drifting ports were allowed: *all four* raw
    // readings (not just their contrast) also exactly match world zero.
    retains_only(&condition(&four_plan,Some(fake_common)),0);
    for (w,p) in packets.into_iter().enumerate() {
        let mut raw = p.map(|t| Some(to_a(t)));
        let six = reduce_port_triplets(SIX.map(|t| t as f64),raw).unwrap();
        assert_eq!(six.status,PortTripletStatus::Projected);
        retains_only(&condition(&six_plan,six.contrast_a),w);
        raw[5] = None;
        let missing = reduce_port_triplets(SIX.map(|t| t as f64),raw).unwrap();
        assert_eq!(missing.status,PortTripletStatus::MissingReadings);
        assert!(missing.contrast_a.is_none());
        assert_eq!(condition(&six_plan,missing.contrast_a).target,six_plan.prior.target);
    }
}

#[test]
fn per_read_current_over_voltage_normalization_manufactures_a_wrong_target() {
    let weights = WeightedSchedule::new(FOUR).unwrap();
    let plan = frozen(Some(&weights));
    let m = train()[0];
    let ids = ["A1/0","B1/1","B2/4","A2/6"];
    let registered: [_;4] = std::array::from_fn(|i| RegisteredVoltageRead {
        id:ids[i], sense_plane: ["fixture terminal P1","fixture terminal P2"][i/2],
        voltage_v: V_MV.map(|v| v/1000.),
    });
    let bias_mv = [101.,99.,99.,101.];
    let mut actual: [_;4] = std::array::from_fn(|i| DeliveredVoltageRead {
        id:ids[i], sense_plane:Some(registered[i].sense_plane), voltage_v:Some([bias_mv[i]/1000.;2]),
    });
    let gate = admit_crossover_voltage(&registered,&actual).unwrap();
    assert!(!gate.admitted && gate.reads.iter().all(|r| r.relation==VoltageWindowRelation::Disjoint));

    // Identical linear conductance on both arms, one constant offset b.
    // Scaling raw I(V) by 100/V also scales b. The fake A−B term in µA is
    // 100*b*(1/101−1/99), although the true difference at 100 mV is zero.
    let norm = |offset: f64| bias_mv.map(|v| {
        let x = 100.*(v/m.z(ACTIVE)+offset)/v;
        amps(x,x)
    });
    for offset in [10.,156.] {
        let q = weighted_port_observation(&weights,norm(offset)).unwrap();
        let expected = -200.*offset/9999./1e6;
        let [lo,hi] = finite(q);
        assert!(lo <= expected && expected <= hi && hi < 0.);
        if offset==156. { retains_only(&condition(&plan,Some(q)),1); }
        // Invalid voltage admission supplies *no* contrast, not a fitted
        // midpoint, "corrected" reading, or negative result for world 0.
        let held = condition(&plan,gate.admitted.then_some(q));
        assert_eq!(held.status,CouponConditionStatus::Unobserved);
        assert_eq!(held.target,plan.prior.target);
    }
    for r in &mut actual { r.voltage_v = Some([0.1;2]); }
    assert!(admit_crossover_voltage(&registered,&actual).unwrap().admitted);
    actual[2].sense_plane = Some("source output, not fixture terminal P2");
    let wrong_plane = admit_crossover_voltage(&registered,&actual).unwrap();
    assert!(!wrong_plane.admitted);
    assert_eq!(wrong_plane.reads[2].plane,VoltagePlaneStatus::Mismatch);
}
