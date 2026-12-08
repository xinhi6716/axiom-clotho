//! Finite synthetic device-to-device replay. A common meter offset or affine
//! drift is not a coupon-specific lead resistance. No target current, coupon
//! reading or generating slope enters the planner.
use std::sync::OnceLock;

use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_inverse_offset_coupon::{plan_offset_coupons, OffsetCouponDevice, OffsetCouponPlan},
    iv_inverse_offset_pair::{
        build_offset_coupon_pairs, OffsetCouponPairPlan, OffsetCouponPairSpec, PairedCouponDesign,
    },
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_monotone_inverse::MonotoneSample,
    iv_offset_abba_observation::{reduce_abba_observation, AbbaStatus},
    iv_offset_coupon_condition::{condition_offset_coupon, CouponCondition, CouponConditionStatus, CouponLeaf},
    iv_offset_coupon_contrast::ContrastNuisance,
};

const UA: f64 = 1e-6;
const BIAS: f64 = 0.100;
const R: f64 = 1000.;
const GAIN: [f64; 2] = [0.9, 1.1];
const TIMES: [f64; 4] = [0., 1., 4., 5.]; // balanced, not equally spaced
// Guard binary64 generation of synthetic raw readings (not the instrument
// noise or a tolerance for cancellation): 1 fA at currents below 1 mA.
const GEN_PAD: f64 = 1e-15;

fn geometry(a: f64, p: f64) -> EffectiveGeometry {
    EffectiveGeometry { area_um2: [a; 2], perimeter_um: [p; 2] }
}

// 04 replay, independent physical coupon IDs, both donor-aliased end worlds.
// The two matched-area P=28 replicas are distinct from the training device.
fn prior() -> &'static OffsetCouponPlan {
    static PLAN: OnceLock<OffsetCouponPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let donors = [(9., 14.), (16., 28.), (25., 46.)].into_iter().enumerate().map(|(n, (a, p))| {
            assert_eq!(p, 2. * a - 4.);
            let samples = (0..=224).map(|s| {
                let j = f64::from(s) / 64.;
                let (i, v) = (a*j, (90.+a)*j);
                MonotoneSample {
                    current_a: [(i-1./512.)*UA, (i+1./512.)*UA],
                    voltage_v: [(v-1./128.)*1e-3, (v+1./128.)*1e-3],
                }
            }).collect();
            InverseSeriesTrace { id: format!("source-{n}"), geometry: geometry(a,p), samples }
        }).collect::<Vec<_>>();
        let j = (1..=37).map(|i| f64::from(i)*UA/32.).collect::<Vec<_>>();
        let cfg = InverseOffsetConfig { delta_um: [0.,1.], rs_ohm: [R,R], max_depth: 7, max_leaves: 128 };
        let knot = [[BIAS, BIAS]];
        let device = |id, a, p| OffsetCouponDevice { id, geometry: geometry(a,p), query_v: &knot };
        plan_offset_coupons(
            &donors, &j, cfg, device("held-six-by-six",36.,24.),
            &[device("active-square",16.,16.), device("reference",16.,28.), device("replica-null",16.,28.)],
            0., 0,
        ).unwrap()
    })
}

fn plan(gain: [f64;2], residue_a: [Option<f64>;2], eta: f64) -> OffsetCouponPairPlan {
    build_offset_coupon_pairs(
        prior(),
        &[
            OffsetCouponPairSpec {id:"square-minus-reference", active:0, reference:1},
            OffsetCouponPairSpec {id:"replica-minus-reference", active:2, reference:1},
        ],
        ContrastNuisance { gain, residue_a },
        // ABBA has four weights with absolute value 1/2: bounded per-read
        // error eta permits contrast-centre error of 2 eta, not eta/sqrt(2).
        2.*eta, 0,
    ).unwrap()
}

fn linked(p: &PairedCouponDesign) -> Vec<CouponLeaf> {
    p.leaves.iter().map(|l| l.linked.clone()).collect()
}

fn projected(ls: &[CouponLeaf], observation: Option<[f64;2]>) -> CouponCondition {
    condition_offset_coupon(ls, &[observation], 1).unwrap()
}

fn holds(c: &CouponCondition, y: f64) -> bool {
    c.target[0].union_a.iter().any(|b| b[0].map_or(true, |x| x <= y) && b[1].map_or(true, |x| y <= x))
}

fn keeps_delta(c: &CouponCondition, d: f64) -> bool {
    c.surviving_cells.iter().any(|i| {
        let [lo,hi] = prior().search().cells[*i].bounds;
        lo <= d && d <= hi
    })
}

fn hull(c: &CouponCondition) -> [f64; 2] {
    let [Some(l), Some(h)] = c.target[0].hull_a.unwrap() else { panic!("finite held hull") };
    [l,h]
}

// Explicit synthetic law for generating observations and scoring *after*
// freezing the design. k is not needed by the native planner.  All training
// geometry has B(1)=3B(0), exactly compensating k(1)=3k(0).
fn slope_ohm(a: f64, p: f64, world: usize) -> f64 {
    let delta = world as f64;
    R + [90_000.,270_000.][world]/(a+p*delta+4.*delta*delta)
}

fn currents(world: usize) -> (f64, f64, f64) {
    (BIAS/slope_ohm(16.,16.,world), BIAS/slope_ohm(16.,28.,world), BIAS/slope_ohm(36.,24.,world))
}

// Signed A B B A readings include the same arbitrary affine baseline and
// independently signed bounded errors. The reported interval is centred on
// the noisy reading, not on the generative truth.
fn packet(
    a: f64, b: f64, gain: f64, intercept: f64, drift: f64, eta: f64, signs: u8,
) -> [Option<[f64;2]>;4] {
    std::array::from_fn(|i| {
        let arm = [a,b,b,a][i];
        let noise = if signs & (1<<i) == 0 { -eta } else { eta };
        let m = gain*arm + intercept + drift*TIMES[i] + noise;
        Some([m-eta-GEN_PAD, m+eta+GEN_PAD])
    })
}

fn observed(raw: [Option<[f64;2]>;4]) -> [f64;2] {
    let result = reduce_abba_observation(TIMES, raw).unwrap();
    assert_eq!(result.status, AbbaStatus::Bounded);
    let Some([Some(l),Some(h)]) = result.contrast_a else { panic!("finite synthetic ABBA") };
    [l,h]
}

fn near_ua(actual_a: f64, expected_ua: f64) {
    assert!((actual_a / UA - expected_ua).abs() < 1e-6, "{} vs {} µA", actual_a/UA, expected_ua);
}

#[test]
fn bounded_gain_and_affine_drift_preserve_a_realized_held_forecast_but_not_a_strong_minimax_win() {
    let eta = 0.10*UA;
    let p = plan(GAIN, [Some(0.);2], eta);
    assert_eq!(p.designs.best_ids, ["square-minus-reference"]);
    // Prospective worst case is over *all* possible observations, before
    // issuing any. It improves much less than the two realized examples.
    let compared = |id| p.designs.ranked.iter().find(|s| s.id == id).unwrap();
    for (id, width) in [("square-minus-reference",11.62572479),("replica-minus-reference",12.11358643)] {
        let [l,h] = compared(id).worst_target_a.unwrap();
        near_ua(h-l,width);
    }
    assert_eq!(compared("square-minus-reference").compatible_pairs, 430);
    let (ls,null) = (linked(&p.pairs[0]), linked(&p.pairs[1]));
    let pre = projected(&ls,None);
    assert_eq!(pre.status, CouponConditionStatus::Unobserved);
    assert_eq!(pre.surviving_cells.len(),32);

    for world in 0..2 {
        let (a,b,target) = currents(world);
        let truth = a-b;
        // All shared gains and per-read |noise|<=eta: the observed *interval*
        // is contained in g*truth +/-4 eta (centre shift 2 eta + band 2 eta).
        let ends = GAIN.map(|g| g*truth);
        let outer = [ends[0].min(ends[1])-4.*eta-8.*GEN_PAD, ends[0].max(ends[1])+4.*eta+8.*GEN_PAD];
        let wide = projected(&ls,Some(outer));
        assert_eq!(wide.surviving_cells.len(),[14,18][world]);
        let [l,h] = hull(&wide);
        near_ua(l,[25.79199219,17.44189453][world]);
        near_ua(h,[29.55548096,21.57241058][world]);
        assert!(holds(&wide,target) && !holds(&wide,currents(1-world).2));
        assert!(keeps_delta(&wide,world as f64) && !keeps_delta(&wide,(1-world) as f64));
        assert!(wide.surviving_cells.iter().all(|&i| {
            let [lo,hi] = prior().search().cells[i].bounds;
            if world==0 { hi<0.5 } else { lo>0.5 }
        }));
        // The proof above covers all intermediate errors. Exercise the raw
        // reduction, projection linkage and true target union separately.
        for gain in [GAIN[0],1.,GAIN[1]] {
            for (offset,rate) in [(0.,0.), (128.*UA,-7.*UA), (-80.*UA,11.*UA)] {
                for signs in 0..16 {
                    let bounds = observed(packet(a,b,gain,offset,rate,eta,signs));
                    assert!(outer[0]<=bounds[0] && bounds[0]<=gain*truth && gain*truth<=bounds[1] && bounds[1]<=outer[1]);
                    let issued = projected(&ls,Some(bounds));
                    assert_eq!(issued.status,CouponConditionStatus::RetainedFinite);
                    assert!(keeps_delta(&issued,world as f64) && holds(&issued,target));
                    assert!(issued.surviving_cells.iter().all(|i| wide.surviving_cells.contains(i)));
                    let same = projected(&null,Some(observed(packet(b,b,gain,offset,rate,eta,signs))));
                    assert_eq!(same.surviving_cells,pre.surviving_cells);
                    assert_eq!(same.target,pre.target);
                }
            }
        }
    }
}

#[test]
fn finite_marginal_outer_boxes_can_leave_the_wrong_offset_cluster_at_larger_read_error() {
    let eta = 0.25*UA;
    let p = plan(GAIN,[Some(0.);2],eta);
    let ls = linked(&p.pairs[0]);
    // In the ideal two-world model, even this noise cannot equalize the ABBA
    // centres. A failure below is failure to exclude under finite outer boxes,
    // not evidence that both analytic models can attain the observed packet.
    let d0 = currents(0).0-currents(0).1;
    let d1 = currents(1).0-currents(1).1;
    assert!(d0==0. && GAIN[0]*(d0-d1)>4.*eta);
    let (a,b,target) = currents(0);
    // Opposing errors (-,+,+,-) move the centre toward the other cluster.
    let issued = projected(&ls,Some(observed(packet(a,b,1.,19.*UA,2.*UA,eta,0b0110))));
    assert!(holds(&issued,target) && keeps_delta(&issued,0.));
    assert!(keeps_delta(&issued,1.)); // not merely an oversize hull bridging a gap
    let s = p.designs.ranked.iter().find(|s| s.id=="square-minus-reference").unwrap();
    let [l,h] = s.worst_target_a.unwrap();
    near_ua(h-l,12.11358643); // all-observation target diameter reverts to prior
}

#[test]
fn coupon_specific_series_drop_can_hide_both_full_lines_and_the_held_truths_remain_distinct() {
    // Prespecify both the ideal comparison and the differential path budget.
    // The latter is in measured amperes at this single registered bias, not
    // an estimated nuisance learned from the subsequent target or readings.
    let ideal = plan([1.;2],[Some(0.);2],0.);
    let bounded = plan([1.;2],[Some(-3.4*UA),Some(0.)],0.);
    let unbounded = plan([1.;2],[None,None],0.);
    let positive = linked(&ideal.pairs[0]);
    let guarded = linked(&bounded.pairs[0]);
    let unknown = linked(&unbounded.pairs[0]);

    // Extra path resistance in *only* the square of world 0: both coupons'
    // effective slopes now agree with clean world 1, not just at +100 mV.
    let extra = (15./8.)*1000.;
    let sq0 = slope_ohm(16.,16.,0) + extra;
    let sq1 = slope_ohm(16.,16.,1);
    let ref0 = slope_ohm(16.,28.,0);
    let ref1 = slope_ohm(16.,28.,1);
    assert_eq!((sq0,ref0),(8500.,6625.));
    assert_eq!((sq0,ref0),(sq1,ref1));
    for mv in [-250.,-100.,0.,50.,100.,250.] {
        let v = mv * 1e-3;
        assert_eq!((v/sq0,v/ref0),(v/sq1,v/ref1));
    }
    let (a0,b0,y0) = currents(0);
    let (a1,b1,y1) = currents(1);
    near_ua(a0-b0,0.);
    near_ua(a1-b1,-3000./901.);
    near_ua(y0,200./7.);
    near_ua(y1,3200./167.);
    assert!(y0-y1>9.*UA);

    let shared_packet = observed(packet(BIAS/sq0,BIAS/ref0,1.,-31.*UA,3.*UA,0.,0));
    let optimistic = projected(&positive,Some(shared_packet));
    assert!(holds(&optimistic,y1) && !holds(&optimistic,y0)); // wrong for world 0
    let admitted = projected(&guarded,Some(shared_packet));
    for (world,y) in [y0,y1].into_iter().enumerate() {
        assert!(keeps_delta(&admitted,world as f64) && holds(&admitted,y));
    }
    let no_bound = projected(&unknown,Some(shared_packet));
    assert_eq!(no_bound.status,CouponConditionStatus::RetainedUnbounded);
    assert_eq!(no_bound.target,projected(&unknown,None).target);
}
